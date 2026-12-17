"""Inspect the archived E032 trace. Reference IDs are used only for scoring."""
import json
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "evaluation" / "20261206T050557_715345Z"


def replay(case):
    required = set(case["expected"]["required_evidence_ids"])
    seen = set()
    rounds = []
    for event in case["actual"]["trace"]:
        if event["stage"] == "agent_round":
            rounds.append(dict(round=event["round"], requested=event["requested_tools"],
                               executed=0, new_ids=0, new_required=0))
        elif event["stage"] == "tool":
            fresh = set(event["ids"]) - seen
            seen.update(fresh)
            row = rounds[-1]
            row["executed"] += 1
            row["new_ids"] += len(fresh)
            row["new_required"] += len(fresh & required)
    return rounds


if __name__ == "__main__":
    cases = json.loads((ARCHIVE / "bad_cases.json").read_text(encoding="utf-8"))
    case = next(item for item in cases if item["case_id"] == "E032")
    rows = replay(case)
    print("E032", case["verdict"], case["latency_seconds"], "seconds")
    for row in rows:
        print(row)
    assert [r["new_required"] for r in rows] == [2, 0, 0]
    assert [r["executed"] for r in rows] == [2, 3, 1]
