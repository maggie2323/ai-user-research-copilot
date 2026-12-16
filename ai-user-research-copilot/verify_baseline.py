"""Recompute aggregate metrics from recorded verdicts without a model call."""

import json
from pathlib import Path

from eval_runner import summarize


def verify():
    folder = Path(__file__).resolve().parent / "evaluation" / "20261206T050557_715345Z"
    rows = [
        json.loads(line)
        for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    failures = json.loads((folder / "bad_cases.json").read_text(encoding="utf-8"))
    assert len({r["case_id"] for r in rows}) == len(rows) == 40
    assert [r for r in rows if r["verdict"] == "FAIL"] == failures
    for key, value in summarize(rows, 40).items():
        assert value == summary[key], key
        if key.endswith("_macro") or "latency" in key or key.startswith("task_success"):
            print(key, value)
    print("Verified", len(rows), "cases including", len(failures), "failures")


if __name__ == "__main__":
    verify()
