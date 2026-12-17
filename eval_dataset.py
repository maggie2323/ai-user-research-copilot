"""inspect and validate the evaluation dataset, without running AI tasks.
python3 eval_dataset.py
python3 eval_dataset.py --case E001
python3 eval_dataset.py --check-kb
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_dataset():
    with (ROOT / "eval_dataset.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate(cases, reference):
    ids = [case["case_id"] for case in cases]
    assert len(cases) == 40 and len(set(ids)) == len(ids), "数量或 ID 有误"
    routes = {"research", "agent", "id_lookup", "feedback_analysis", "clarify", None}
    for case in cases:
        expected = case["expected"]
        assert isinstance(case["question"], str)
        assert expected["route"] in routes and expected["status"]
        assert expected["must_cover"] and isinstance(expected["must_not"], list)
        required = set(expected.get("required_evidence_ids", []))
        allowed = set(expected.get("allowed_evidence_ids", []))
        assert required <= allowed <= set(reference["records"]), case["case_id"]
        if expected["status"] == "no_evidence":
            assert not allowed, case["case_id"]
        if "record_id" in expected:
            assert (
                reference["records"][expected["record_id"]] == expected["record_text"]
            )
        if "missing_id" in expected:
            assert expected["missing_id"] in reference["expected_missing_ids"]
        if "feedback" in expected:
            assert expected["feedback"] in case["question"]
            issues = expected["issue_expectations"]
            assert bool(issues) == (expected["status"] == "pending_review")
            for issue in issues:
                assert issue["evidence_example"] in expected["feedback"]
    print(f"PASS: {len(cases)} 条用例，ID、结构及参考标签一致。")


def check_kb(reference):
    import chromadb

    collection = chromadb.PersistentClient(
        path=str(ROOT / "chroma_data")
    ).get_collection("user_interviews")
    data = collection.get(include=["documents"])
    actual = dict(zip(data["ids"], data["documents"]))
    mismatches = []
    for i, text in reference["records"].items():
        if actual.get(i) != text:
            mismatches.append(i)
            print(f"CHECK {i}: 预期={text!r} 实际={actual.get(i)!r}")
    for i in reference["expected_missing_ids"]:
        if i in actual:
            mismatches.append(i)
            print(f"CHECK {i}: 预期不存在，但本地存在。")
    extras = sorted(set(actual) - set(reference["records"]))
    print(f"本地记录数: {len(actual)}; 参考记录数: {len(reference['records'])}")
    if extras:
        print("新增/额外记录（需人工核对是否影响预期答案）:", extras)
    if mismatches or extras:
        print("REVIEW: 请先核对差异，再冻结评估数据集。")
    else:
        print("PASS: 本地知识库与参考快照一致。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="显示指定用例，例如 E001")
    parser.add_argument(
        "--check-kb", action="store_true", help="核对本地 Chroma 原文，不调用模型"
    )
    args = parser.parse_args()
    cases = load_dataset()
    reference = json.loads((ROOT / "eval_reference.json").read_text(encoding="utf-8"))
    validate(cases, reference)
    for group, count in Counter(case["group"] for case in cases).items():
        print(f"{group}: {count}")
    if args.case:
        case = next((c for c in cases if c["case_id"] == args.case), None)
        if case is None:
            parser.error("未找到该 case_id")
        print(json.dumps(case, ensure_ascii=False, indent=2))
    if args.check_kb:
        check_kb(reference)


if __name__ == "__main__":
    main()
