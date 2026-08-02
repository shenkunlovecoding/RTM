#!/usr/bin/env python3
"""Knowledge probes for RTM-1.1-XL.

The evaluator is deliberately independent of lm-evaluation-harness.  It
supports the original WorldTokenizer and a custom pruned RWKV vocabulary,
and reports closed-book/open-book answer likelihoods, candidate rank, and
tokenizer-normalized loss.  The open-book condition is a control: it helps
separate missing parametric knowledge from an inability to use an explicitly
provided fact.

Examples
--------
Generate the checked-in probe set::

    python scripts/knowledge_probe_rtm1.py build \
      --output data/knowledge_probe_v1.jsonl

Evaluate one checkpoint::

    python scripts/knowledge_probe_rtm1.py evaluate \
      --config research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json \
      --checkpoint out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7/latest.pt \
      --probe data/knowledge_probe_v1.jsonl \
      --output out/knowledge_probe/65k

The 32K run uses its custom vocabulary::

    python scripts/knowledge_probe_rtm1.py evaluate \
      --config out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/config.json \
      --checkpoint out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/latest.pt \
      --vocab out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/pyrwkv_vocab.txt \
      --probe data/knowledge_probe_v1.jsonl \
      --output out/knowledge_probe/32k
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch
from pyrwkv_tokenizer import RWKVTokenizer

# Allow direct execution from the repository root without requiring an
# editable install of the ``research`` package.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.rtm1.config import load_config
from research.rtm1.model import RTM1Lite
from research.rtm1.tokenization import (
    checkpoint_model_state,
    make_tokenizer,
    validate_checkpoint_vocab_size,
    validate_tokenizer_vocab_size,
)


# Each row is: domain, subject, question, answer, distractors, evidence.
# The probe intentionally uses stable facts, short answers, and plausible
# distractors.  The answers are not copied into the question text.
_FACTS: tuple[tuple[str, str, str, str, tuple[str, ...], str], ...] = (
    ("physics", "speed of light", "What is the speed of light in vacuum?", "299792458 metres per second", ("299792458 kilometres per second", "299792458 miles per second", "299792458 metres per hour"), "The speed of light in vacuum is exactly 299792458 metres per second."),
    ("physics", "boiling point of water", "At standard sea-level pressure, at what temperature does water boil?", "100 degrees Celsius", ("0 degrees Celsius", "50 degrees Celsius", "212 degrees Celsius"), "At standard sea-level pressure, water boils at 100 degrees Celsius."),
    ("physics", "absolute zero", "What temperature is absolute zero on the Celsius scale?", "minus 273.15 degrees Celsius", ("minus 100 degrees Celsius", "0 degrees Celsius", "273.15 degrees Celsius"), "Absolute zero is minus 273.15 degrees Celsius."),
    ("physics", "gravity", "What is the approximate acceleration due to gravity near Earth's surface?", "9.8 metres per second squared", ("1.6 metres per second squared", "98 metres per second squared", "9.8 kilometres per second squared"), "The approximate acceleration due to gravity near Earth's surface is 9.8 metres per second squared."),
    ("physics", "sound in vacuum", "Can sound propagate through a perfect vacuum?", "no", ("yes", "only at night", "only at low temperature"), "Sound is a mechanical wave and cannot propagate through a perfect vacuum."),
    ("physics", "electric current unit", "What is the SI unit of electric current?", "ampere", ("volt", "ohm", "watt"), "The SI unit of electric current is the ampere."),
    ("physics", "pluto classification", "What is Pluto classified as?", "dwarf planet", ("gas giant", "asteroid", "moon"), "Pluto is classified as a dwarf planet."),
    ("physics", "newton's second law", "What equation expresses Newton's second law of motion?", "F equals m a", ("E equals m c squared", "V equals I R", "P equals m g"), "Newton's second law is expressed as F equals m a."),
    ("physics", "energy conservation", "What does the law of conservation of energy state?", "energy cannot be created or destroyed", ("energy is always destroyed", "mass is always created", "temperature never changes"), "The law of conservation of energy states that energy cannot be created or destroyed, only transformed."),
    ("biology", "human chromosomes", "How many chromosomes are in a typical human somatic cell?", "46", ("23", "44", "92"), "A typical human somatic cell contains 46 chromosomes."),
    ("biology", "mitochondria", "What organelle is commonly called the powerhouse of the cell?", "mitochondrion", ("ribosome", "nucleus", "Golgi apparatus"), "The mitochondrion is commonly called the powerhouse of the cell."),
    ("biology", "insulin", "Which organ produces insulin?", "pancreas", ("liver", "kidney", "thyroid"), "The pancreas produces insulin."),
    ("biology", "red blood cells", "What protein carries oxygen in human red blood cells?", "hemoglobin", ("collagen", "keratin", "insulin"), "Hemoglobin carries oxygen in human red blood cells."),
    ("biology", "human heart", "How many chambers does the human heart have?", "four", ("two", "three", "six"), "The human heart has four chambers."),
    ("biology", "largest organ", "What is the largest organ of the human body?", "skin", ("liver", "heart", "lung"), "The skin is the largest organ of the human body."),
    ("biology", "vitamin C deficiency", "Which disease is caused by severe vitamin C deficiency?", "scurvy", ("rickets", "beriberi", "pellagra"), "Severe vitamin C deficiency causes scurvy."),
    ("biology", "penicillin", "Who is credited with discovering penicillin?", "Alexander Fleming", ("Louis Pasteur", "Marie Curie", "Gregor Mendel"), "Alexander Fleming is credited with discovering penicillin."),
    ("biology", "photosynthesis", "Which gas do plants take in during photosynthesis?", "carbon dioxide", ("oxygen", "nitrogen", "hydrogen"), "During photosynthesis, plants take in carbon dioxide."),
    ("geography", "Australia capital", "What is the capital city of Australia?", "Canberra", ("Sydney", "Melbourne", "Perth"), "Canberra is the capital city of Australia."),
    ("geography", "Japan capital", "What is the capital city of Japan?", "Tokyo", ("Kyoto", "Osaka", "Hiroshima"), "Tokyo is the capital city of Japan."),
    ("geography", "Brazil language", "What is the official language of Brazil?", "Portuguese", ("Spanish", "English", "French"), "Portuguese is the official language of Brazil."),
    ("geography", "largest ocean", "Which is the largest ocean on Earth?", "Pacific Ocean", ("Atlantic Ocean", "Indian Ocean", "Arctic Ocean"), "The Pacific Ocean is the largest ocean on Earth."),
    ("geography", "equator", "What is the latitude of the Equator?", "zero degrees", ("23.5 degrees north", "45 degrees north", "90 degrees north"), "The Equator is at zero degrees latitude."),
    ("geography", "Sahara", "What is the Sahara?", "the largest hot desert", ("the largest rainforest", "a mountain range", "an ocean"), "The Sahara is the largest hot desert in the world."),
    ("geography", "Everest", "What is the highest mountain above sea level?", "Mount Everest", ("K2", "Mount Kilimanjaro", "Denali"), "Mount Everest is the highest mountain above sea level."),
    ("geography", "Nile location", "On which continent is most of the Nile River located?", "Africa", ("Asia", "Europe", "South America"), "The Nile River is located in Africa."),
    ("geography", "Earth shape", "What is the approximate shape of Earth?", "an oblate spheroid", ("a perfect cube", "a flat disk", "a perfect sphere"), "Earth is approximately an oblate spheroid, slightly flattened at the poles."),
    ("history", "Magna Carta", "In what year was the Magna Carta first sealed?", "1215", ("1066", "1492", "1776"), "The Magna Carta was first sealed in 1215."),
    ("history", "French Revolution", "In what year did the French Revolution begin?", "1789", ("1648", "1815", "1914"), "The French Revolution began in 1789."),
    ("history", "US Declaration", "In what year was the United States Declaration of Independence adopted?", "1776", ("1492", "1789", "1812"), "The United States Declaration of Independence was adopted in 1776."),
    ("history", "Berlin Wall", "In what year did the Berlin Wall fall?", "1989", ("1945", "1961", "1999"), "The Berlin Wall fell in 1989."),
    ("history", "United Nations", "In what year was the United Nations founded?", "1945", ("1919", "1939", "1955"), "The United Nations was founded in 1945."),
    ("history", "World War II", "In what year did World War II end?", "1945", ("1939", "1942", "1950"), "World War II ended in 1945."),
    ("history", "printing press", "Who is commonly associated with the European movable-type printing press?", "Johannes Gutenberg", ("Leonardo da Vinci", "Isaac Newton", "Galileo Galilei"), "Johannes Gutenberg is commonly associated with the European movable-type printing press."),
    ("history", "Apollo 11", "In what year did Apollo 11 land humans on the Moon?", "1969", ("1959", "1972", "1981"), "Apollo 11 landed humans on the Moon in 1969."),
    ("history", "Renaissance", "In which country did the Renaissance begin?", "Italy", ("France", "England", "Germany"), "The Renaissance began in Italy."),
    ("computing", "Python creator", "Who created the Python programming language?", "Guido van Rossum", ("Dennis Ritchie", "James Gosling", "Bjarne Stroustrup"), "Guido van Rossum created the Python programming language."),
    ("computing", "HTTP port", "What is the conventional default port for HTTP?", "80", ("22", "25", "443"), "The conventional default port for HTTP is 80."),
    ("computing", "HTTPS port", "What is the conventional default port for HTTPS?", "443", ("53", "80", "8080"), "The conventional default port for HTTPS is 443."),
    ("computing", "binary", "What base does the binary number system use?", "base two", ("base eight", "base ten", "base sixteen"), "The binary number system uses base two."),
    ("computing", "SQL", "What does SQL traditionally stand for?", "Structured Query Language", ("Simple Question Language", "System Queue Logic", "Sequential Query Link"), "SQL traditionally stands for Structured Query Language."),
    ("computing", "Git creator", "Who originally created Git?", "Linus Torvalds", ("Dennis Ritchie", "Ken Thompson", "Tim Berners-Lee"), "Linus Torvalds originally created Git."),
    ("computing", "RAM volatility", "Is ordinary RAM volatile or nonvolatile memory?", "volatile", ("nonvolatile", "permanent", "optical"), "Ordinary RAM is volatile memory and loses its contents when power is removed."),
    ("computing", "JSON", "What does JSON stand for?", "JavaScript Object Notation", ("Java Source Open Network", "Joined System Object Names", "JavaScript Output Number"), "JSON stands for JavaScript Object Notation."),
    ("computing", "Linux", "What is Linux primarily?", "an operating system kernel", ("a database language", "a web browser", "a graphics format"), "Linux is primarily an operating system kernel."),
    ("math", "prime number", "What is the smallest prime number?", "2", ("0", "1", "3"), "The smallest prime number is 2."),
    ("math", "pi", "What is the approximate value of pi to two decimal places?", "3.14", ("2.14", "3.41", "4.13"), "The approximate value of pi to two decimal places is 3.14."),
    ("math", "Pythagorean theorem", "For a right triangle, what equation relates the side lengths?", "a squared plus b squared equals c squared", ("a plus b equals c", "a squared minus b squared equals c", "a b equals c squared"), "For a right triangle, the Pythagorean theorem is a squared plus b squared equals c squared."),
    ("math", "derivative", "What is the derivative of x squared with respect to x?", "2x", ("x", "x cubed", "2"), "The derivative of x squared with respect to x is 2x."),
    ("math", "integral", "What is an antiderivative of one with respect to x?", "x", ("x squared", "one half x", "zero"), "An antiderivative of one with respect to x is x, up to an additive constant."),
    ("math", "factorial", "What is zero factorial?", "1", ("0", "undefined", "infinity"), "Zero factorial is 1."),
    ("math", "square root", "What is the principal square root of 144?", "12", ("10", "14", "72"), "The principal square root of 144 is 12."),
    ("math", "natural logarithm", "What symbol commonly denotes the natural logarithm?", "ln", ("lg", "sin", "exp"), "The natural logarithm is commonly denoted by ln."),
    ("math", "Fibonacci", "What are the first two numbers in the conventional Fibonacci sequence?", "0 and 1", ("1 and 1", "2 and 3", "0 and 2"), "The conventional Fibonacci sequence begins with 0 and 1."),
    ("chemistry", "water formula", "What is the chemical formula for water?", "H2O", ("CO2", "O2", "NaCl"), "The chemical formula for water is H2O."),
    ("chemistry", "table salt", "What compound is commonly called table salt?", "sodium chloride", ("potassium iodide", "calcium carbonate", "carbon dioxide"), "Table salt is sodium chloride."),
    ("chemistry", "neutral pH", "What pH value is neutral at room temperature approximately?", "7", ("0", "5", "14"), "A pH of approximately 7 is neutral at room temperature."),
    ("chemistry", "carbon atomic number", "What is the atomic number of carbon?", "6", ("4", "8", "12"), "Carbon has atomic number 6."),
    ("chemistry", "periodic table", "Who is credited with creating the first widely recognized periodic table?", "Dmitri Mendeleev", ("Antoine Lavoisier", "Ernest Rutherford", "Michael Faraday"), "Dmitri Mendeleev is credited with creating the first widely recognized periodic table."),
    ("chemistry", "oxygen symbol", "What is the chemical symbol for oxygen?", "O", ("Ox", "Og", "C"), "The chemical symbol for oxygen is O."),
    ("chemistry", "gold symbol", "What is the chemical symbol for gold?", "Au", ("Ag", "Gd", "Go"), "The chemical symbol for gold is Au."),
    ("chemistry", "Avogadro constant", "What is the approximate Avogadro constant?", "6.022 times 10 to the 23", ("6.022 times 10 to the 3", "9.81 times 10 to the 2", "3.14 times 10 to the 8"), "The Avogadro constant is approximately 6.022 times 10 to the 23 per mole."),
    ("chemistry", "carbon dioxide", "Which two elements make up carbon dioxide?", "carbon and oxygen", ("carbon and hydrogen", "calcium and oxygen", "copper and zinc"), "Carbon dioxide is made of carbon and oxygen."),
    ("astronomy", "Sun", "What type of astronomical object is the Sun?", "a star", ("a planet", "a galaxy", "a comet"), "The Sun is a star."),
    ("astronomy", "Earth position", "Which planet is third from the Sun?", "Earth", ("Venus", "Mars", "Jupiter"), "Earth is the third planet from the Sun."),
    ("astronomy", "Moon", "What is the Moon relative to Earth?", "a natural satellite", ("a star", "a nebula", "a dwarf planet"), "The Moon is Earth's natural satellite."),
    ("astronomy", "light-year", "What does a light-year measure?", "distance", ("time", "mass", "temperature"), "A light-year is a unit of distance, equal to the distance light travels in one year."),
    ("astronomy", "Milky Way", "What is the Milky Way?", "a galaxy", ("a planet", "a star", "a comet"), "The Milky Way is the galaxy that contains the Solar System."),
    ("astronomy", "largest planet", "Which is the largest planet in the Solar System?", "Jupiter", ("Saturn", "Earth", "Neptune"), "Jupiter is the largest planet in the Solar System."),
    ("astronomy", "hottest planet", "Which planet has the highest average surface temperature?", "Venus", ("Mercury", "Mars", "Jupiter"), "Venus has the highest average surface temperature among the planets."),
    ("astronomy", "red planet", "Which planet is commonly called the Red Planet?", "Mars", ("Venus", "Jupiter", "Saturn"), "Mars is commonly called the Red Planet."),
    ("astronomy", "solar eclipse", "During a solar eclipse, what comes between the Sun and Earth?", "the Moon", ("Mars", "Venus", "Jupiter"), "During a solar eclipse, the Moon comes between the Sun and Earth."),
)


def _probe_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, (domain, subject, question, answer, distractors, evidence) in enumerate(_FACTS, 1):
        rows.append(
            {
                "id": f"kp-v1-{index:03d}",
                "domain": domain,
                "subject": subject,
                "question": question,
                "question_variants": [
                    question,
                    f"According to factual knowledge, {question[0].lower() + question[1:]}",
                    f"Answer briefly: {question}",
                ],
                "answer": answer,
                "aliases": [answer],
                "distractors": list(distractors),
                "evidence": evidence,
                "source": "curated_stable_fact",
                "contamination_note": "Stable public fact; check corpus overlap before treating as unseen knowledge.",
            }
        )
    return rows


def write_probe_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _probe_rows()
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_probe_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.is_dir():
        all_path = path / "all.jsonl"
        paths = [all_path] if all_path.exists() else sorted(path.glob("*.jsonl"))
        if not paths:
            raise ValueError(f"probe directory has no JSONL files: {path}")
    else:
        paths = [path]
    for source_path in paths:
        with source_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                required = {"id", "domain", "question_variants", "answer", "distractors", "evidence"}
                missing = required - set(row)
                if missing:
                    raise ValueError(f"{source_path}:{line_number}: missing fields {sorted(missing)}")
                if not row["question_variants"] or not row["answer"]:
                    raise ValueError(f"{source_path}:{line_number}: empty question or answer")
                if row["answer"] in row["distractors"]:
                    raise ValueError(f"{source_path}:{line_number}: answer is also a distractor")
                rows.append(row)
    if not rows:
        raise ValueError(f"probe file is empty: {path}")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"probe IDs are not unique: {path}")
    return rows


def _load_tokenizer(config_name: str, vocab_path: str | None) -> RWKVTokenizer:
    return make_tokenizer(config_name, vocab_path)


def _load_model(config_path: Path, checkpoint_path: Path, device: torch.device, dtype: torch.dtype) -> RTM1Lite:
    config = load_config(config_path)
    model = RTM1Lite(config).to(device=device, dtype=dtype)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint_model_state(checkpoint)
    validate_checkpoint_vocab_size(state, config.vocab_size)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model


def _score_batch(
    model: RTM1Lite,
    tokenizer: RWKVTokenizer,
    prompts_and_continuations: list[tuple[str, str]],
    *,
    device: torch.device,
    loop_steps: int,
    batch_size: int,
) -> list[dict[str, float | int | bool]]:
    """Score continuations with teacher forcing in padded causal batches."""
    encoded: list[tuple[list[int], list[int]]] = []
    for prompt, continuation in prompts_and_continuations:
        prompt_ids = list(tokenizer.encode(prompt))
        continuation_ids = list(tokenizer.encode(continuation))
        if not prompt_ids or not continuation_ids:
            raise ValueError("knowledge probe produced an empty prompt or continuation")
        if len(prompt_ids) + len(continuation_ids) > model.config.ctx_len:
            raise ValueError("knowledge probe exceeds model context length")
        encoded.append((prompt_ids, continuation_ids))

    results: list[dict[str, float | int | bool]] = []
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            max_len = max(len(prompt) + len(cont) for prompt, cont in batch)
            # Right padding is safe because every scored logit precedes its
            # own continuation and causal states cannot see later padding.
            token_ids = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            positions: list[list[int]] = []
            targets: list[list[int]] = []
            for row_index, (prompt, continuation) in enumerate(batch):
                full = prompt + continuation
                token_ids[row_index, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
                positions.append(list(range(len(prompt) - 1, len(full) - 1)))
                targets.append(continuation)
            hidden = model.forward_hidden(token_ids, loop_steps=loop_steps)
            selected_hidden = torch.cat(
                [hidden[i].index_select(0, torch.tensor(pos, device=device)) for i, pos in enumerate(positions)],
                dim=0,
            )
            logits = model.lm_head(selected_hidden).float()
            offset = 0
            for (_, continuation), pos, target in zip(batch, positions, targets):
                count = len(target)
                row_logits = logits[offset : offset + count]
                offset += count
                log_probs = torch.log_softmax(row_logits, dim=-1)
                target_tensor = torch.tensor(target, dtype=torch.long, device=device)
                token_logprob = float(log_probs.gather(1, target_tensor[:, None]).sum().cpu())
                greedy = bool((row_logits.argmax(dim=-1) == target_tensor).all().cpu())
                byte_count = len(tokenizer.decode(target).encode("utf-8"))
                results.append(
                    {
                        "logprob": token_logprob,
                        "nll": -token_logprob,
                        "nll_per_token": -token_logprob / len(target),
                        "nll_per_byte": -token_logprob / max(1, byte_count),
                        "token_count": len(target),
                        "byte_count": byte_count,
                        "greedy": greedy,
                    }
                )
    return results


def _condition_prompt(question: str, evidence: str | None) -> str:
    if evidence is None:
        return f"Question: {question}\nAnswer:"
    return f"Context: {evidence}\nQuestion: {question}\nAnswer:"


def evaluate(
    *,
    config_path: Path,
    checkpoint_path: Path,
    vocab_path: str | None,
    probe_path: Path,
    output_dir: Path,
    device_name: str,
    dtype_name: str,
    loop_steps: int | None,
    batch_size: int,
) -> None:
    rows = read_probe_file(probe_path)
    config = load_config(config_path)
    effective_vocab_path = vocab_path or config.tokenizer_vocab_path
    tokenizer = _load_tokenizer(config.tokenizer, effective_vocab_path)
    tokenizer_vocab_size = validate_tokenizer_vocab_size(
        tokenizer,
        config.vocab_size,
        effective_vocab_path,
    )
    device = torch.device(device_name)
    dtype = getattr(torch, dtype_name)
    model = _load_model(config_path, checkpoint_path, device, dtype)
    effective_loop_steps = config.loop_max if loop_steps is None else loop_steps

    jobs: list[tuple[str, str, str, int, int]] = []
    # (condition, probe_id, prompt, candidate_index, variant_index)
    prompt_pairs: list[tuple[str, str]] = []
    for row in rows:
        candidates = [row["answer"], *row["distractors"]]
        for variant_index, question in enumerate(row["question_variants"]):
            for condition, evidence in (("closed", None), ("open", row["evidence"])):
                prompt = _condition_prompt(question, evidence)
                for candidate_index, candidate in enumerate(candidates):
                    jobs.append((condition, row["id"], prompt, candidate_index, variant_index))
                    prompt_pairs.append((prompt, " " + candidate))

    scores = _score_batch(
        model,
        tokenizer,
        prompt_pairs,
        device=device,
        loop_steps=effective_loop_steps,
        batch_size=batch_size,
    )
    model_info = {
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "vocab_path": effective_vocab_path,
        "vocab_size": config.vocab_size,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "device": str(device),
        "dtype": dtype_name,
        "loop_steps": effective_loop_steps,
        "probe_count": len(rows),
        "candidate_count": 1 + len(rows[0]["distractors"]),
    }

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    cursor = 0
    for condition, probe_id, prompt, candidate_index, variant_index in jobs:
        result = {**scores[cursor], "candidate_index": candidate_index, "condition": condition, "variant_index": variant_index}
        grouped[(probe_id, condition, variant_index)].append(result)
        cursor += 1

    per_probe: list[dict[str, Any]] = []
    for row in rows:
        probe_result: dict[str, Any] = {
            "id": row["id"],
            "domain": row["domain"],
            "subject": row["subject"],
            "question": row["question"],
            "answer": row["answer"],
            "source": row.get("source"),
            "conditions": {},
        }
        for condition in ("closed", "open"):
            variants: list[dict[str, Any]] = []
            for variant_index in range(len(row["question_variants"])):
                candidate_results = grouped[(row["id"], condition, variant_index)]
                ranked = sorted(candidate_results, key=lambda item: float(item["nll_per_token"]))
                correct = next(item for item in candidate_results if int(item["candidate_index"]) == 0)
                variants.append(
                    {
                        "variant_index": variant_index,
                        "correct": correct,
                        "candidate_rank": 1 + next(i for i, item in enumerate(ranked) if int(item["candidate_index"]) == 0),
                        "candidate_scores": candidate_results,
                    }
                )
            probe_result["conditions"][condition] = {
                "top1_accuracy": statistics.mean(int(value["candidate_rank"] == 1) for value in variants),
                "greedy_accuracy": statistics.mean(int(value["correct"]["greedy"]) for value in variants),
                "mean_nll_per_token": statistics.mean(float(value["correct"]["nll_per_token"]) for value in variants),
                "mean_nll_per_byte": statistics.mean(float(value["correct"]["nll_per_byte"]) for value in variants),
                "mean_token_count": statistics.mean(int(value["correct"]["token_count"]) for value in variants),
                "variants": variants,
            }
        closed = probe_result["conditions"]["closed"]
        opened = probe_result["conditions"]["open"]
        probe_result["context_gain_nll_per_byte"] = closed["mean_nll_per_byte"] - opened["mean_nll_per_byte"]
        probe_result["context_gain_top1"] = opened["top1_accuracy"] - closed["top1_accuracy"]
        per_probe.append(probe_result)

    def aggregate(items: Iterable[dict[str, Any]]) -> dict[str, float]:
        values = list(items)
        return {
            "probe_count": len(values),
            "closed_top1_accuracy": statistics.mean(item["conditions"]["closed"]["top1_accuracy"] for item in values),
            "open_top1_accuracy": statistics.mean(item["conditions"]["open"]["top1_accuracy"] for item in values),
            "closed_greedy_accuracy": statistics.mean(item["conditions"]["closed"]["greedy_accuracy"] for item in values),
            "open_greedy_accuracy": statistics.mean(item["conditions"]["open"]["greedy_accuracy"] for item in values),
            "closed_nll_per_byte": statistics.mean(item["conditions"]["closed"]["mean_nll_per_byte"] for item in values),
            "open_nll_per_byte": statistics.mean(item["conditions"]["open"]["mean_nll_per_byte"] for item in values),
            "context_gain_nll_per_byte": statistics.mean(item["context_gain_nll_per_byte"] for item in values),
            "context_gain_top1": statistics.mean(item["context_gain_top1"] for item in values),
            "mean_token_count_closed": statistics.mean(item["conditions"]["closed"]["mean_token_count"] for item in values),
        }

    summary: dict[str, Any] = {"model": model_info, "overall": aggregate(per_probe), "domains": {}}
    for domain in sorted({row["domain"] for row in per_probe}):
        summary["domains"][domain] = aggregate(item for item in per_probe if item["domain"] == domain)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for item in per_probe:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    _write_markdown_report(output_dir / "report.md", summary, per_probe)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _write_markdown_report(path: Path, summary: dict[str, Any], per_probe: list[dict[str, Any]]) -> None:
    model = summary["model"]
    overall = summary["overall"]
    lines = [
        "# RTM-1.1-XL 知识探针报告",
        "",
        f"- 词表：{model['vocab_size']}（tokenizer={model['tokenizer_vocab_size']}）",
        f"- checkpoint：`{model['checkpoint']}`",
        f"- 探针数：{model['probe_count']}，每条 3 种问法、4 个候选答案",
        "",
        "## 总体结果",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 闭卷候选 Top-1 | {overall['closed_top1_accuracy']:.4f} |",
        f"| 开卷候选 Top-1 | {overall['open_top1_accuracy']:.4f} |",
        f"| 闭卷 greedy token accuracy | {overall['closed_greedy_accuracy']:.4f} |",
        f"| 开卷 greedy token accuracy | {overall['open_greedy_accuracy']:.4f} |",
        f"| 闭卷 answer NLL / byte | {overall['closed_nll_per_byte']:.4f} |",
        f"| 开卷 answer NLL / byte | {overall['open_nll_per_byte']:.4f} |",
        f"| 开卷带来的 NLL / byte 改善 | {overall['context_gain_nll_per_byte']:.4f} |",
        f"| 闭卷平均答案 token 数 | {overall['mean_token_count_closed']:.2f} |",
        "",
        "## 分领域",
        "",
        "| 领域 | 探针数 | 闭卷 Top-1 | 开卷 Top-1 | NLL/byte 改善 |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain, values in summary["domains"].items():
        lines.append(
            f"| {domain} | {values['probe_count']} | {values['closed_top1_accuracy']:.4f} | "
            f"{values['open_top1_accuracy']:.4f} | {values['context_gain_nll_per_byte']:.4f} |"
        )
    lines += ["", "## 优先检查的探针", "", "按闭卷与开卷 NLL/byte 差距排序；差距大且开卷成功的项目更像参数记忆/检索缺口。", ""]
    for item in sorted(per_probe, key=lambda value: value["context_gain_nll_per_byte"], reverse=True)[:20]:
        closed = item["conditions"]["closed"]
        opened = item["conditions"]["open"]
        lines.append(
            f"- `{item['id']}` [{item['domain']}] {item['subject']}: "
            f"closed={closed['top1_accuracy']:.2f}, open={opened['top1_accuracy']:.2f}, "
            f"NLL/byte gain={item['context_gain_nll_per_byte']:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_results(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                result[item["id"]] = item
    return result


def compare_runs(left_dir: Path, right_dir: Path, output_dir: Path, left_name: str, right_name: str) -> None:
    """Create a paired 65K/32K comparison without rerunning the models."""
    left_summary = _read_json(left_dir / "summary.json")
    right_summary = _read_json(right_dir / "summary.json")
    left_results = _read_results(left_dir / "results.jsonl")
    right_results = _read_results(right_dir / "results.jsonl")
    if set(left_results) != set(right_results):
        raise ValueError("comparison runs do not contain the same probe IDs")

    metrics = (
        "closed_top1_accuracy",
        "open_top1_accuracy",
        "closed_nll_per_byte",
        "open_nll_per_byte",
        "context_gain_nll_per_byte",
        "mean_token_count_closed",
    )
    overall: dict[str, dict[str, float]] = {}
    for metric in metrics:
        left_value = float(left_summary["overall"][metric])
        right_value = float(right_summary["overall"][metric])
        overall[metric] = {left_name: left_value, right_name: right_value, "delta_right_minus_left": right_value - left_value}

    domains: dict[str, dict[str, dict[str, float]]] = {}
    for domain in sorted(left_summary["domains"]):
        domains[domain] = {}
        for metric in metrics:
            left_value = float(left_summary["domains"][domain][metric])
            right_value = float(right_summary["domains"][domain][metric])
            domains[domain][metric] = {left_name: left_value, right_name: right_value, "delta_right_minus_left": right_value - left_value}

    per_probe: list[dict[str, Any]] = []
    for probe_id, left_item in left_results.items():
        right_item = right_results[probe_id]
        per_probe.append(
            {
                "id": probe_id,
                "domain": left_item["domain"],
                "subject": left_item["subject"],
                "closed_nll_per_byte_delta": right_item["conditions"]["closed"]["mean_nll_per_byte"] - left_item["conditions"]["closed"]["mean_nll_per_byte"],
                "open_nll_per_byte_delta": right_item["conditions"]["open"]["mean_nll_per_byte"] - left_item["conditions"]["open"]["mean_nll_per_byte"],
                "closed_top1_delta": right_item["conditions"]["closed"]["top1_accuracy"] - left_item["conditions"]["closed"]["top1_accuracy"],
                "open_top1_delta": right_item["conditions"]["open"]["top1_accuracy"] - left_item["conditions"]["open"]["top1_accuracy"],
            }
        )
    comparison = {
        "left": left_summary["model"],
        "right": right_summary["model"],
        "left_name": left_name,
        "right_name": right_name,
        "overall": overall,
        "domains": domains,
        "per_probe": per_probe,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# RTM-1.1-XL 65K / 32K 知识探针对比",
        "",
        f"左侧：{left_name}；右侧：{right_name}。delta = 右侧 - 左侧。",
        "",
        "## 总体",
        "",
        "| 指标 | 左侧 | 右侧 | delta |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "closed_top1_accuracy": "闭卷候选 Top-1",
        "open_top1_accuracy": "开卷候选 Top-1",
        "closed_nll_per_byte": "闭卷 NLL/byte",
        "open_nll_per_byte": "开卷 NLL/byte",
        "context_gain_nll_per_byte": "上下文 NLL/byte 改善",
        "mean_token_count_closed": "闭卷平均答案 token 数",
    }
    for metric in metrics:
        values = overall[metric]
        lines.append(f"| {labels[metric]} | {values[left_name]:.4f} | {values[right_name]:.4f} | {values['delta_right_minus_left']:+.4f} |")
    lines += ["", "## 分领域", "", "| 领域 | 闭卷 Top-1 delta | 开卷 Top-1 delta | 闭卷 NLL/byte delta | 开卷 NLL/byte delta |", "|---|---:|---:|---:|---:|"]
    for domain, values in domains.items():
        lines.append(
            f"| {domain} | {values['closed_top1_accuracy']['delta_right_minus_left']:+.4f} | "
            f"{values['open_top1_accuracy']['delta_right_minus_left']:+.4f} | "
            f"{values['closed_nll_per_byte']['delta_right_minus_left']:+.4f} | "
            f"{values['open_nll_per_byte']['delta_right_minus_left']:+.4f} |"
        )
    lines += ["", "## 32K 相对 65K 的最大闭卷 NLL 回退", ""]
    for item in sorted(per_probe, key=lambda value: value["closed_nll_per_byte_delta"], reverse=True)[:15]:
        lines.append(f"- `{item['id']}` [{item['domain']}] {item['subject']}: {item['closed_nll_per_byte_delta']:+.4f}")
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"overall": overall, "domains": domains}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="write the built-in stable-fact probe set")
    build.add_argument("--output", type=Path, required=True)
    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate one RTM checkpoint")
    evaluate_parser.add_argument("--config", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        help="override config.tokenizer_vocab_path",
    )
    evaluate_parser.add_argument("--probe", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser.add_argument("--device", default="cuda")
    evaluate_parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    evaluate_parser.add_argument("--loop-steps", type=int, default=None)
    evaluate_parser.add_argument("--batch-size", type=int, default=16)
    compare = subparsers.add_parser("compare", help="compare two completed evaluation directories")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--left-name", default="left")
    compare.add_argument("--right-name", default="right")
    args = parser.parse_args()
    if args.command == "build":
        write_probe_file(args.output)
        print(f"wrote {len(_probe_rows())} probes to {args.output}")
    elif args.command == "evaluate":
        evaluate(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            vocab_path=args.vocab,
            probe_path=args.probe,
            output_dir=args.output,
            device_name=args.device,
            dtype_name=args.dtype,
            loop_steps=args.loop_steps,
            batch_size=args.batch_size,
        )
    else:
        compare_runs(args.left, args.right, args.output, args.left_name, args.right_name)


if __name__ == "__main__":
    main()
