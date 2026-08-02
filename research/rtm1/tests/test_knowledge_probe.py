from __future__ import annotations

import json

from scripts.knowledge_probe_rtm1 import _condition_prompt, _probe_rows, read_probe_file, write_probe_file


def test_builtin_probe_set_is_balanced_and_reproducible(tmp_path):
    rows = _probe_rows()
    assert len(rows) == 72
    assert {row["domain"] for row in rows} == {
        "astronomy",
        "biology",
        "chemistry",
        "computing",
        "geography",
        "history",
        "math",
        "physics",
    }
    assert all(len(row["question_variants"]) == 3 for row in rows)
    assert all(len(row["distractors"]) == 3 for row in rows)
    assert len({row["id"] for row in rows}) == len(rows)

    output = tmp_path / "probe.jsonl"
    write_probe_file(output)
    loaded = read_probe_file(output)
    assert loaded == rows
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0])["source"] == "curated_stable_fact"


def test_probe_prompt_has_separate_closed_and_open_controls():
    closed = _condition_prompt("What is water's formula?", None)
    opened = _condition_prompt("What is water's formula?", "Water is H2O.")
    assert "Context:" not in closed
    assert "Context: Water is H2O." in opened
    assert closed.endswith("Question: What is water's formula?\nAnswer:")
