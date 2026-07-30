from __future__ import annotations

from types import MethodType, SimpleNamespace

import torch

from research.rtm1_lite.lm_eval_model import RTM1LiteLM


class _Tokenizer:
    eos_token_id = 0

    @staticmethod
    def encode(text: str) -> list[int]:
        return [ord(char) - 96 for char in text]

    @staticmethod
    def decode(tokens: list[int]) -> str:
        return "".join(chr(token + 96) for token in tokens)


class _ConstructOnlyRTM(RTM1LiteLM):
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _adapter(*, ctx_len: int = 4, attention_impl: str = "causal") -> RTM1LiteLM:
    adapter = object.__new__(RTM1LiteLM)
    adapter._rank = 0
    adapter._world_size = 1
    adapter._device = torch.device("cpu")
    adapter.config = SimpleNamespace(
        ctx_len=ctx_len,
        attention_impl=attention_impl,
        value_residual_mode="native",
    )
    adapter.tokenizer = _Tokenizer()
    adapter.loop_steps = 4
    adapter.prefill_chunk_size = None
    adapter._batch_size = 1
    adapter._max_gen_toks = 4
    return adapter


def test_create_from_arg_obj_deduplicates_cli_device() -> None:
    adapter = _ConstructOnlyRTM.create_from_arg_obj(
        {"config": "config.json", "device": "cpu"},
        {"device": "cuda", "batch_size": 1, "max_batch_size": None},
    )

    assert adapter.kwargs == {
        "config": "config.json",
        "device": "cuda",
        "batch_size": 1,
    }


def test_score_covers_empty_context_and_long_continuation_once() -> None:
    adapter = _adapter(ctx_len=4)
    model_inputs: list[list[int]] = []

    def selected_logits(
        _self, token_ids: list[int], positions: torch.Tensor
    ) -> torch.Tensor:
        model_inputs.append(list(token_ids))
        result = torch.full((len(positions), 16), -50.0)
        for row, position in enumerate(positions.tolist()):
            result[row, (token_ids[position] + 1) % 16] = 0.0
        return result

    adapter._selected_logits = MethodType(selected_logits, adapter)

    value, greedy = adapter._score([], [1, 2, 3, 4, 5, 6])

    assert value == 0.0
    assert greedy
    assert model_inputs == [[0, 1, 2, 3], [2, 3, 4, 5]]
    assert all(len(tokens) <= adapter.max_length for tokens in model_inputs)


def test_score_preserves_largest_context_suffix_that_fits() -> None:
    adapter = _adapter(ctx_len=4)
    model_inputs: list[list[int]] = []

    def selected_logits(
        _self, token_ids: list[int], positions: torch.Tensor
    ) -> torch.Tensor:
        model_inputs.append(list(token_ids))
        return torch.zeros(len(positions), 16)

    adapter._selected_logits = MethodType(selected_logits, adapter)
    adapter._score([6, 7, 8, 9], [10, 11])

    assert model_inputs == [[7, 8, 9, 10]]


def test_selected_logits_projects_only_requested_hidden_rows() -> None:
    adapter = _adapter(ctx_len=8)

    class _Model:
        def __init__(self) -> None:
            self.projected_shapes: list[tuple[int, ...]] = []

        @staticmethod
        def forward_hidden(
            ids: torch.Tensor, *, loop_steps: int
        ) -> torch.Tensor:
            del loop_steps
            return ids[:, :, None].expand(-1, -1, 3).float()

        def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
            self.projected_shapes.append(tuple(hidden.shape))
            return torch.zeros(hidden.shape[0], 16)

    adapter.model = _Model()
    positions = torch.tensor([2, 5], dtype=torch.long)

    logits = adapter._selected_logits([1, 2, 3, 4, 5, 6], positions)

    assert logits.shape == (2, 16)
    assert adapter.model.projected_shapes == [(2, 3)]


def test_score_many_length_sorts_and_right_pads_causal_batch() -> None:
    adapter = _adapter(ctx_len=4)
    adapter._batch_size = 2
    batch_shapes: list[tuple[int, ...]] = []
    padded_rows: list[list[int]] = []

    def selected_logits_batch(
        _self,
        token_ids: torch.Tensor,
        positions: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        batch_shapes.append(tuple(token_ids.shape))
        padded_rows.extend(token_ids.tolist())
        outputs = []
        for row, sample_positions in zip(token_ids, positions):
            logits = torch.full((len(sample_positions), 16), -50.0)
            for index, position in enumerate(sample_positions.tolist()):
                logits[index, (int(row[position]) + 1) % 16] = 0.0
            outputs.append(logits)
        return outputs

    adapter._selected_logits_batch = MethodType(
        selected_logits_batch, adapter
    )

    results = adapter._score_many(
        [([8, 9], [10, 11]), ([0], [1, 2, 3, 4])],
        description="test",
        disable_tqdm=True,
    )

    assert results == [(0.0, True), (0.0, True)]
    assert batch_shapes == [(2, 4)]
    assert padded_rows == [[0, 1, 2, 3], [8, 9, 10, 0]]


def test_generate_until_removes_stop_string() -> None:
    adapter = _adapter(ctx_len=8)

    def logits(_self, token_ids: list[int]) -> torch.Tensor:
        result = torch.full((len(token_ids), 16), -50.0)
        result[-1, len(token_ids)] = 0.0
        return result

    adapter._logits = MethodType(logits, adapter)
    request = SimpleNamespace(args=("z", {"until": ["bc"], "max_gen_toks": 4}))

    assert adapter.generate_until([request], disable_tqdm=True) == ["a"]


def test_generate_until_incremental_decode_passes_batch_vector() -> None:
    adapter = _adapter(ctx_len=8, attention_impl="sl_frpa")
    adapter.prefill_chunk_size = 4

    class _IncrementalModel:
        def __init__(self) -> None:
            self.decode_shapes: list[tuple[int, ...]] = []

        @staticmethod
        def init_incremental_state(
            batch_size: int, *, device: torch.device
        ) -> dict:
            assert batch_size == 1
            assert device.type == "cpu"
            return {}

        @staticmethod
        def prefill_incremental(
            ids: torch.Tensor,
            state: dict,
            *,
            loop_steps: int,
            chunk_size: int | None,
        ) -> tuple[torch.Tensor, dict]:
            assert ids.ndim == 2
            assert loop_steps == 4
            assert chunk_size == 4
            logits = torch.full((1, 16), -50.0)
            logits[0, 1] = 0.0
            return logits, state

        def forward_incremental(
            self,
            token_ids: torch.Tensor,
            state: dict,
            *,
            loop_steps: int,
        ) -> tuple[torch.Tensor, dict]:
            self.decode_shapes.append(tuple(token_ids.shape))
            assert loop_steps == 4
            logits = torch.full((1, 16), -50.0)
            logits[0, 0] = 0.0
            return logits, state

    adapter.model = _IncrementalModel()
    request = SimpleNamespace(args=("z", {"max_gen_toks": 2}))

    assert adapter.generate_until([request], disable_tqdm=True) == ["a"]
    assert adapter.model.decode_shapes == [(1,)]


def test_generate_until_batches_equal_length_prompts_and_freezes_finished() -> None:
    adapter = _adapter(ctx_len=8, attention_impl="sl_frpa")
    adapter._batch_size = 2

    class _BatchedIncrementalModel:
        def __init__(self) -> None:
            self.init_batch_sizes: list[int] = []
            self.decode_ids: list[list[int]] = []

        def init_incremental_state(
            self, batch_size: int, *, device: torch.device
        ) -> dict:
            assert device.type == "cpu"
            self.init_batch_sizes.append(batch_size)
            return {}

        @staticmethod
        def prefill_incremental(
            ids: torch.Tensor,
            state: dict,
            *,
            loop_steps: int,
            chunk_size: int | None,
        ) -> tuple[torch.Tensor, dict]:
            assert ids.shape == (2, 1)
            del loop_steps, chunk_size
            logits = torch.full((2, 16), -50.0)
            logits[0, 1] = 0.0
            logits[1, 2] = 0.0
            return logits, state

        def forward_incremental(
            self,
            token_ids: torch.Tensor,
            state: dict,
            *,
            loop_steps: int,
        ) -> tuple[torch.Tensor, dict]:
            assert loop_steps == 4
            self.decode_ids.append(token_ids.tolist())
            logits = torch.full((2, 16), -50.0)
            logits[:, 0] = 0.0
            return logits, state

    adapter.model = _BatchedIncrementalModel()
    requests = [
        SimpleNamespace(args=("z", {"until": ["a"], "max_gen_toks": 3})),
        SimpleNamespace(args=("y", {"max_gen_toks": 3})),
    ]

    assert adapter.generate_until(requests, disable_tqdm=True) == ["", "b"]
    assert adapter.model.init_batch_sizes == [2]
    assert adapter.model.decode_ids == [[0, 2]]
