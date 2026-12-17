"""import a completed eval_runner baseline into a local SQLite database.
No model calls. Original evaluation files are read-only.
"""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

SCHEMA = """
CREATE TABLE eval_cases (
    case_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    group_name TEXT NOT NULL,
    question TEXT NOT NULL,
    expected_route TEXT,
    actual_route TEXT,
    expected_status TEXT NOT NULL,
    actual_status TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('PASS','FAIL','REVIEW')),
    route_ok INTEGER,
    status_ok INTEGER NOT NULL,
    latency_seconds REAL NOT NULL,
    citation_precision REAL,
    citation_recall REAL,
    retrieval_recall REAL,
    semantic_ok INTEGER,
    grounded INTEGER,
    tool_calls INTEGER,
    agent_rounds INTEGER,
    cache_hits INTEGER,
    answer TEXT,
    judge_reason TEXT,
    failed_checks TEXT NOT NULL
);
CREATE TABLE api_calls (
    case_id TEXT NOT NULL REFERENCES eval_cases(case_id),
    phase TEXT NOT NULL CHECK (phase IN ('product','judge')),
    attempt_no INTEGER NOT NULL,
    success INTEGER NOT NULL CHECK (success IN (0,1)),
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    PRIMARY KEY (case_id, phase, attempt_no)
);
"""


def load_baseline(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not (
        summary.get("valid_baseline") is True
        and summary.get("run_complete") is True
        and summary.get("planned") == summary.get("executed") == len(rows) == 40
        and summary.get("not_run") == 0
    ):
        raise ValueError(
            "需要完整的 40 条 Baseline；不能使用 bad_cases.json 或中止的报告。"
        )
    if {r["case_id"] for r in rows} != {f"E{i:03d}" for i in range(1, 41)}:
        raise ValueError("用例 ID 缺失或重复。")
    counts = Counter(r["verdict"] for r in rows)
    if any(counts[k] != summary[k.lower()] for k in ("PASS", "FAIL", "REVIEW")):
        raise ValueError("results.jsonl 与 summary.json 的判定统计不一致。")
    for phase in ("product", "judge"):
        calls = [a for r in rows for a in r[f"{phase}_api_usage"]]
        known = [a["total_tokens"] for a in calls if a["total_tokens"] is not None]
        actual = dict(
            attempts=len(calls),
            successful_requests=sum(a["success"] for a in calls),
            requests_with_token_usage=len(known),
            reported_total_tokens=sum(known),
        )
        if actual != summary[f"{phase}_usage"]:
            raise ValueError(f"{phase} API 统计与 summary.json 不一致。")
    return rows, summary


def import_rows(conn, rows, run_id):
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    with conn:
        for r in rows:
            e, a, m, checks = r["expected"], r["actual"], r["metrics"], r["checks"]
            result, judge = a["result"], r.get("judge")
            semantic = (
                None
                if judge is None
                else int(
                    judge["coverage_ok"]
                    and judge["constraints_ok"]
                    and judge["labels_ok"] is not False
                )
            )
            values = (
                r["case_id"],
                run_id,
                r["group"],
                r["question"],
                e["route"],
                (a.get("decision") or {}).get("route"),
                e["status"],
                result["status"],
                r["verdict"],
                None if e["route"] is None else checks["route"],
                checks["status"],
                r["latency_seconds"],
                m.get("citation_precision"),
                m.get("citation_recall"),
                m.get("retrieval_recall"),
                semantic,
                None if judge is None else judge["grounded"],
                m.get("tool_calls"),
                m.get("agent_rounds"),
                m.get("cache_hits"),
                result.get("answer") or result.get("message"),
                None if judge is None else judge["reason"],
                json.dumps([k for k, v in checks.items() if not v], ensure_ascii=False),
            )
            conn.execute(
                "INSERT INTO eval_cases VALUES (" + ",".join("?" for _ in values) + ")",
                values,
            )
            for phase in ("product", "judge"):
                for i, call in enumerate(r[f"{phase}_api_usage"], 1):
                    conn.execute(
                        "INSERT INTO api_calls VALUES (?,?,?,?,?,?,?,?)",
                        (
                            r["case_id"],
                            phase,
                            i,
                            call["success"],
                            call["model"],
                            call["prompt_tokens"],
                            call["completion_tokens"],
                            call["total_tokens"],
                        ),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--db", type=Path, default=Path("evaluation.db"))
    args = parser.parse_args()
    if args.db.exists():
        parser.exit(
            1,
            f"数据库已存在：{args.db}。为避免覆盖，请直接查询它，或使用 --db 指定新文件。\n",
        )
    try:
        rows, summary = load_baseline(args.run_folder)
        # Reserve a new file exclusively; never overwrite an existing database.
        with args.db.open("xb"):
            pass
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"导入前检查失败：{exc}\n")
    try:
        conn = sqlite3.connect(args.db)
        try:
            import_rows(conn, rows, args.run_folder.name)
            n = conn.execute("SELECT COUNT(*) FROM eval_cases").fetchone()[0]
            calls = conn.execute("SELECT COUNT(*) FROM api_calls").fetchone()[0]
            counts = dict(
                conn.execute(
                    "SELECT verdict, COUNT(*) FROM eval_cases GROUP BY verdict"
                )
            )
            if n != len(rows) or calls != sum(
                summary[f"{p}_usage"]["attempts"] for p in ("product", "judge")
            ):
                raise ValueError("导入后记录数不一致。")
            print("PASS: Baseline 与 summary.json 统计一致。")
            print(f"数据库：{args.db.resolve()}")
            print(f"eval_cases: {n} 条任务记录")
            print(f"api_calls: {calls} 条 API 请求记录")
            print(
                f"PASS: {counts.get('PASS', 0)} | FAIL: {counts.get('FAIL', 0)} | REVIEW: {counts.get('REVIEW', 0)}"
            )
            print("未调用 API；未修改原始评估文件。")
        finally:
            conn.close()
    except Exception as exc:
        args.db.unlink(missing_ok=True)
        parser.exit(1, f"导入失败，已清理本次新建的数据库：{exc}\n")


if __name__ == "__main__":
    main()
