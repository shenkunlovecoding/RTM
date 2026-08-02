#!/usr/bin/env python3
"""Build per-domain RTM knowledge-probe JSONL files.

The v2 probe set keeps the original stable-fact controls and adds deterministic
MMLU test questions.  MMLU provides four answer choices, so its questions are
particularly suitable for closed-book candidate ranking.  The ``evidence``
field intentionally reveals the correct answer and is marked as a control;
it measures whether RTM can use an explicit answer, not external retrieval.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.knowledge_probe_rtm1 import _probe_rows


DOMAIN_CONFIGS: dict[str, str] = {
    "astronomy": "astronomy",
    "biology": "college_biology",
    "chemistry": "college_chemistry",
    "computing": "college_computer_science",
    "geography": "high_school_geography",
    "history": "high_school_world_history",
    "math": "college_mathematics",
    "physics": "college_physics",
}


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _variants(question: str) -> list[str]:
    question = question.strip()
    lower = question[:1].lower() + question[1:]
    return [
        question,
        f"According to factual knowledge, {lower}",
        f"Answer briefly: {question}",
    ]


def _stable_by_domain() -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {domain: [] for domain in DOMAIN_CONFIGS}
    for row in _probe_rows():
        copied = dict(row)
        copied["source"] = "curated_stable_fact"
        result[row["domain"]].append(copied)
    return result


def _mmlu_rows(domain: str, config_name: str, count: int, seed: int, existing_questions: set[str]) -> list[dict[str, Any]]:
    dataset = load_dataset("cais/mmlu", config_name, split="test")
    candidates: list[dict[str, Any]] = []
    for source_index, item in enumerate(dataset):
        question = str(item["question"]).strip()
        choices = [str(value).strip() for value in item["choices"]]
        answer_index = int(item["answer"])
        if not question or len(choices) != 4 or not 0 <= answer_index < 4:
            continue
        if len({_norm(value) for value in choices}) != 4:
            continue
        if _norm(question) in existing_questions:
            continue
        answer = choices[answer_index]
        distractors = [value for index, value in enumerate(choices) if index != answer_index]
        candidates.append(
            {
                "domain": domain,
                "subject": str(item.get("subject") or config_name),
                "question": question,
                "question_variants": _variants(question),
                "answer": answer,
                "aliases": [answer],
                "distractors": distractors,
                "evidence": f"Reference answer for this control probe: {answer}",
                "source": "cais/mmlu",
                "source_dataset": "cais/mmlu",
                "source_config": config_name,
                "source_split": "test",
                "source_index": source_index,
                "evidence_mode": "answer_revealed_control",
                "contamination_note": "Public benchmark item; do not treat as unseen training knowledge.",
            }
        )
    random.Random(seed).shuffle(candidates)
    if len(candidates) < count:
        raise RuntimeError(f"{config_name} has only {len(candidates)} usable questions; need {count}")
    return candidates[:count]


def build(output_dir: Path, *, seed: int, total_per_domain: int) -> None:
    if total_per_domain < 9:
        raise ValueError("total_per_domain must keep all nine stable facts per domain")
    stable = _stable_by_domain()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "version": "knowledge_probe_v2",
        "seed": seed,
        "total_per_domain": total_per_domain,
        "domains": {},
        "sources": {
            "stable": "curated stable facts carried over from knowledge_probe_v1",
            "mmlu": "cais/mmlu test split",
        },
    }
    for domain_index, (domain, config_name) in enumerate(DOMAIN_CONFIGS.items()):
        rows = list(stable[domain])
        if len(rows) != 9:
            raise RuntimeError(f"expected 9 stable probes for {domain}, got {len(rows)}")
        existing_questions = {_norm(row["question"]) for row in rows}
        rows.extend(_mmlu_rows(domain, config_name, total_per_domain - len(rows), seed + domain_index, existing_questions))
        if len(rows) != total_per_domain:
            raise AssertionError((domain, len(rows)))
        for index, row in enumerate(rows, 1):
            row = dict(row)
            row["id"] = f"kp-v2-{domain}-{index:03d}"
            row["domain"] = domain
            rows[index - 1] = row
        domain_path = output_dir / f"{domain}.jsonl"
        with domain_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        all_rows.extend(rows)
        manifest["domains"][domain] = {
            "file": domain_path.name,
            "count": len(rows),
            "stable_count": len(stable[domain]),
            "mmlu_count": len(rows) - len(stable[domain]),
            "mmlu_config": config_name,
        }

    all_path = output_dir / "all.jsonl"
    with all_path.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["all_file"] = all_path.name
    manifest["count"] = len(all_rows)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--total-per-domain", type=int, default=100)
    args = parser.parse_args()
    build(args.output_dir, seed=args.seed, total_per_domain=args.total_per_domain)


if __name__ == "__main__":
    main()
