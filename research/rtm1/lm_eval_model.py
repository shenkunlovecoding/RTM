"""lm-evaluation-harness adapter for RTM-1-lite.

Load through ``scripts/lm_eval_rtm1.py`` with ``--model rtm1_lite``. Likelihood
uses the regular sequence forward so perplexity and multiple-choice tasks share
the training model's logits. Generation uses the stateful prefill and
incremental decode path when the configured attention backend supports it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm

from research.rtm1.config import load_config
from research.rtm1.model import RTM1Lite
from research.rtm1.tokenization import (
    checkpoint_model_state,
    make_tokenizer,
    safe_decode_tokens,
    validate_checkpoint_vocab_size,
    validate_tokenizer_vocab_size,
)


@dataclass(frozen=True)
class _ScoreWindow:
    request_index: int
    token_ids: list[int]
    positions: list[int]
    targets: list[int]


@dataclass(frozen=True)
class _GenerationItem:
    request_index: int
    prompt: list[int]
    stop: list[str]
    max_new: int


@register_model("rtm1_lite", "rtm1-lite")
class RTM1LiteLM(LM):
    @classmethod
    def create_from_arg_obj(
        cls,
        arg_dict: dict[str, Any],
        additional_config: dict[str, Any] | None = None,
    ) -> "RTM1LiteLM":
        """Merge CLI defaults without passing duplicate keyword arguments."""
        extra = {
            key: value
            for key, value in (additional_config or {}).items()
            if value is not None
        }
        return cls(**{**arg_dict, **extra})

    def __init__(
        self,
        config: str,
        checkpoint: str,
        device: str = "cuda",
        loop_steps: int | None = None,
        dtype: str = "bfloat16",
        prefill_chunk_size: int | None = None,
        batch_size: int | str = 1,
        max_gen_toks: int = 256,
        **_: Any,
    ) -> None:
        super().__init__()
        self._device = torch.device(device)
        self.config = load_config(config)
        self.loop_steps = loop_steps if loop_steps is not None else self.config.loop_max
        self.prefill_chunk_size = prefill_chunk_size
        if isinstance(batch_size, str) and batch_size.startswith("auto"):
            raise ValueError(
                "RTM likelihood batching requires an integer --batch_size"
            )
        self._batch_size = int(batch_size)
        if self._batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._max_gen_toks = int(max_gen_toks)
        if not 1 <= self._max_gen_toks < self.config.ctx_len:
            raise ValueError(
                "max_gen_toks must be in [1, ctx_len)"
            )
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = make_tokenizer(
            self.config.tokenizer,
            self.config.tokenizer_vocab_path,
        )
        validate_tokenizer_vocab_size(
            self.tokenizer,
            self.config.vocab_size,
            self.config.tokenizer_vocab_path,
        )
        self.model = RTM1Lite(self.config).to(self._device, dtype=torch_dtype)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = checkpoint_model_state(payload)
        validate_checkpoint_vocab_size(state, self.config.vocab_size)
        self.model.load_state_dict(state)
        self.model.eval()
        self._dtype = torch_dtype

    @property
    def eot_token_id(self) -> int:
        # RWKVTokenizer has no mandatory EOS for the corpus, but harness needs
        # a stable integer for generation bookkeeping.
        return int(getattr(self.tokenizer, "eos_token_id", 0) or 0)

    @property
    def max_length(self) -> int:
        return self.config.ctx_len

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def tok_encode(self, string: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return list(self.tokenizer.encode(string))

    def tok_decode(self, tokens: list[int]) -> str:
        return safe_decode_tokens(self.tokenizer, tokens)

    def _hidden(self, token_ids: list[int]) -> torch.Tensor:
        if not token_ids:
            token_ids = [self.eot_token_id]
        ids = torch.tensor([token_ids[-self.max_length :]], dtype=torch.long, device=self._device)
        with torch.inference_mode():
            return self.model.forward_hidden(
                ids, loop_steps=self.loop_steps
            )[0]

    def _logits(self, token_ids: list[int]) -> torch.Tensor:
        hidden = self._hidden(token_ids)
        with torch.inference_mode():
            return self.model.lm_head(hidden).float()

    def _selected_logits(
        self,
        token_ids: list[int],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Project only hidden rows whose next-token logits will be scored."""
        hidden = self._hidden(token_ids)
        selected_hidden = hidden.index_select(0, positions)
        with torch.inference_mode():
            return self.model.lm_head(selected_hidden).float()

    def _selected_logits_batch(
        self,
        token_ids: torch.Tensor,
        positions: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Run an equal-padded causal batch and project its scored rows."""
        with torch.inference_mode():
            hidden = self.model.forward_hidden(
                token_ids, loop_steps=self.loop_steps
            )
            selected_hidden = torch.cat(
                [
                    hidden[index].index_select(0, sample_positions)
                    for index, sample_positions in enumerate(positions)
                ],
                dim=0,
            )
            logits = self.model.lm_head(selected_hidden).float()
        return list(logits.split([len(value) for value in positions]))

    def _score_windows(
        self,
        request_index: int,
        context: list[int],
        continuation: list[int],
    ) -> list[_ScoreWindow]:
        if not continuation:
            return []
        history = list(context) if context else [self.eot_token_id]
        windows = []
        offset = 0
        while offset < len(continuation):
            # A causal forward needs one preceding token but does not need the
            # final target token as input. This permits up to max_length scored
            # targets without ever passing max_length + 1 tokens to the model.
            target_count = min(self.max_length, len(continuation) - offset)
            targets_list = continuation[offset : offset + target_count]
            prefix_capacity = self.max_length - target_count + 1
            prefix = history[-max(1, prefix_capacity) :]
            model_input = prefix + targets_list[:-1]
            windows.append(
                _ScoreWindow(
                    request_index=request_index,
                    token_ids=model_input,
                    positions=list(
                        range(
                            len(prefix) - 1,
                            len(prefix) - 1 + target_count,
                        )
                    ),
                    targets=targets_list,
                )
            )
            history.extend(targets_list)
            offset += target_count
        return windows

    def _score(self, context: list[int], continuation: list[int]) -> tuple[float, bool]:
        windows = self._score_windows(0, context, continuation)
        if not windows:
            return 0.0, True
        total = 0.0
        greedy = True
        for window in windows:
            positions = torch.tensor(
                window.positions, dtype=torch.long, device=self._device
            )
            targets = torch.tensor(
                window.targets, dtype=torch.long, device=self._device
            )
            selected = self._selected_logits(window.token_ids, positions)
            logp = torch.log_softmax(selected, dim=-1)
            total += float(logp.gather(1, targets[:, None]).sum().cpu())
            greedy = greedy and bool((selected.argmax(-1) == targets).all())
        return total, greedy

    def _score_many(
        self,
        encoded_requests: list[tuple[list[int], list[int]]],
        *,
        description: str,
        disable_tqdm: bool,
    ) -> list[tuple[float, bool]]:
        totals = [0.0] * len(encoded_requests)
        greedy = [True] * len(encoded_requests)
        windows = [
            window
            for request_index, (context, continuation) in enumerate(encoded_requests)
            for window in self._score_windows(
                request_index, context, continuation
            )
        ]
        remaining = [0] * len(encoded_requests)
        for window in windows:
            remaining[window.request_index] += 1

        progress = tqdm(
            total=len(encoded_requests),
            desc=description,
            disable=disable_tqdm or self.rank != 0,
        )
        progress.update(sum(count == 0 for count in remaining))
        windows.sort(key=lambda window: len(window.token_ids), reverse=True)
        for begin in range(0, len(windows), self.batch_size):
            batch = windows[begin : begin + self.batch_size]
            padded_length = max(len(window.token_ids) for window in batch)
            ids = torch.full(
                (len(batch), padded_length),
                self.eot_token_id,
                dtype=torch.long,
                device=self._device,
            )
            positions = []
            for index, window in enumerate(batch):
                ids[index, : len(window.token_ids)] = torch.tensor(
                    window.token_ids,
                    dtype=torch.long,
                    device=self._device,
                )
                positions.append(
                    torch.tensor(
                        window.positions,
                        dtype=torch.long,
                        device=self._device,
                    )
                )
            selected_batch = self._selected_logits_batch(ids, positions)
            for window, selected in zip(batch, selected_batch):
                targets = torch.tensor(
                    window.targets,
                    dtype=torch.long,
                    device=self._device,
                )
                logp = torch.log_softmax(selected, dim=-1)
                request_index = window.request_index
                totals[request_index] += float(
                    logp.gather(1, targets[:, None]).sum().cpu()
                )
                greedy[request_index] = greedy[request_index] and bool(
                    (selected.argmax(-1) == targets).all()
                )
                remaining[request_index] -= 1
                if remaining[request_index] == 0:
                    progress.update(1)
        progress.close()
        return list(zip(totals, greedy))

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        encoded = [
            (self.tok_encode(context), self.tok_encode(continuation))
            for context, continuation in (request.args for request in requests)
        ]
        return self._score_many(
            encoded,
            description="Running RTM loglikelihood requests",
            disable_tqdm=disable_tqdm,
        )

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        encoded = [([], self.tok_encode(request.args[0])) for request in requests]
        return [
            value
            for value, _ in self._score_many(
                encoded,
                description="Running RTM rolling loglikelihood requests",
                disable_tqdm=disable_tqdm,
            )
        ]

    def _generation_items(self, requests) -> list[_GenerationItem]:
        items = []
        for request_index, request in enumerate(requests):
            context, gen_kwargs = request.args
            stop = gen_kwargs.get("until", [])
            if isinstance(stop, str):
                stop = [stop]
            if gen_kwargs.get("do_sample", False):
                raise ValueError("RTM lm_eval adapter currently supports greedy generation only")
            temperature = gen_kwargs.get("temperature")
            if temperature not in (None, 0, 0.0):
                raise ValueError("RTM greedy generation requires temperature=0")
            max_new = min(
                int(gen_kwargs.get("max_gen_toks", self.max_gen_toks)),
                self.max_length - 1,
            )
            prompt = self.tok_encode(context) or [self.eot_token_id]
            # The stateful SL-FRPA cache has a fixed ctx_len capacity. Reserve
            # requested decode positions and retain the newest prompt suffix.
            prompt = prompt[-max(1, self.max_length - max_new) :]
            items.append(
                _GenerationItem(
                    request_index=request_index,
                    prompt=prompt,
                    stop=list(stop),
                    max_new=max_new,
                )
            )
        return items

    def _generate_regular(self, item: _GenerationItem) -> str:
        generated: list[int] = []
        for _ in range(item.max_new):
            next_id = int(
                self._logits(item.prompt + generated)[-1].argmax()
            )
            if next_id == self.eot_token_id:
                break
            generated.append(next_id)
            text = self.tok_decode(generated)
            stop_positions = [
                text.find(value) for value in item.stop if value
            ]
            stop_positions = [
                position for position in stop_positions if position >= 0
            ]
            if stop_positions:
                return text[: min(stop_positions)]
        return self.tok_decode(generated)

    def _generate_incremental_batch(
        self,
        batch: list[_GenerationItem],
    ) -> list[str]:
        ids = torch.tensor(
            [item.prompt for item in batch],
            dtype=torch.long,
            device=self._device,
        )
        state = self.model.init_incremental_state(
            len(batch), device=self._device
        )
        with torch.inference_mode():
            logits, state = self.model.prefill_incremental(
                ids,
                state,
                loop_steps=self.loop_steps,
                chunk_size=self.prefill_chunk_size,
            )

        generated = [[] for _ in batch]
        outputs: list[str | None] = [None] * len(batch)
        active = [True] * len(batch)
        for _ in range(max(item.max_new for item in batch)):
            next_ids = logits.argmax(dim=-1)
            decode_ids = torch.full(
                (len(batch),),
                self.eot_token_id,
                dtype=torch.long,
                device=self._device,
            )
            for index, item in enumerate(batch):
                if not active[index]:
                    continue
                next_id = int(next_ids[index])
                if next_id == self.eot_token_id:
                    outputs[index] = self.tok_decode(generated[index])
                    active[index] = False
                    continue
                generated[index].append(next_id)
                text = self.tok_decode(generated[index])
                stop_positions = [
                    text.find(value) for value in item.stop if value
                ]
                stop_positions = [
                    position
                    for position in stop_positions
                    if position >= 0
                ]
                if stop_positions:
                    outputs[index] = text[: min(stop_positions)]
                    active[index] = False
                    continue
                if len(generated[index]) >= item.max_new:
                    outputs[index] = text
                    active[index] = False
                    continue
                decode_ids[index] = next_id

            if not any(active):
                break
            with torch.inference_mode():
                logits, state = self.model.forward_incremental(
                    decode_ids,
                    state,
                    loop_steps=self.loop_steps,
                )

        return [
            output
            if output is not None
            else self.tok_decode(tokens)
            for output, tokens in zip(outputs, generated)
        ]

    def generate_until(self, requests, disable_tqdm: bool = False):
        items = self._generation_items(requests)
        outputs = [""] * len(items)
        progress = tqdm(
            total=len(items),
            desc="Running RTM generation requests",
            disable=disable_tqdm or self.rank != 0,
        )
        use_incremental = (
            self.config.attention_impl == "sl_frpa"
            and self.config.value_residual_mode == "native"
        )
        if not use_incremental:
            for item in items:
                outputs[item.request_index] = self._generate_regular(item)
                progress.update(1)
            progress.close()
            return outputs

        buckets: dict[int, list[_GenerationItem]] = {}
        for item in items:
            buckets.setdefault(len(item.prompt), []).append(item)
        for prompt_length in sorted(buckets, reverse=True):
            bucket = buckets[prompt_length]
            for begin in range(0, len(bucket), self.batch_size):
                batch = bucket[begin : begin + self.batch_size]
                batch_outputs = self._generate_incremental_batch(batch)
                for item, output in zip(batch, batch_outputs):
                    outputs[item.request_index] = output
                progress.update(len(batch))
        progress.close()
        return outputs
