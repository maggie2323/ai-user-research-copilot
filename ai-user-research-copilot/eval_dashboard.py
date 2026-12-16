"""read-only Evaluation Dashboard for the import_baseline SQLite database.
Run: python3 -m streamlit run eval_dashboard.py
Check database without Streamlit: python3 eval_dashboard.py --check
No model calls, no database writes.
"""

import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "evaluation.db"


def open_db(path=DB_PATH):
    # mode=ro prevents SQLite from creating or modifying a database.
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def where_group(group=None, alias=""):
    return (
        (f" WHERE {alias}group_name = ?", (group,)) if group is not None else ("", ())
    )


def percentile(values, p):
    # Same nearest-rank definition as eval_runner, not interpolated percentile.
    return values[math.ceil(len(values) * p) - 1] if values else None


def query_metrics(conn, group=None):
    where, params = where_group(group)
    row = conn.execute(
        """
        SELECT COUNT(*) AS n,
               COUNT(CASE WHEN verdict = 'PASS' THEN 1 END) AS passed,
               COUNT(CASE WHEN verdict = 'FAIL' THEN 1 END) AS failed,
               COUNT(CASE WHEN verdict = 'REVIEW' THEN 1 END) AS review,
               AVG(CASE WHEN verdict = 'PASS' THEN 1.0 ELSE 0.0 END) AS success_rate,
               AVG(route_ok) AS routing_accuracy, COUNT(route_ok) AS routing_n,
               AVG(status_ok) AS status_accuracy, COUNT(status_ok) AS status_n,
               AVG(semantic_ok) AS semantic_acceptance, COUNT(semantic_ok) AS semantic_n,
               AVG(grounded) AS groundedness, COUNT(grounded) AS grounded_n,
               AVG(1.0-grounded) AS hallucination_proxy,
               AVG(citation_precision) AS citation_precision, COUNT(citation_precision) AS precision_n,
               AVG(citation_recall) AS citation_recall, COUNT(citation_recall) AS recall_n,
               AVG(retrieval_recall) AS retrieval_recall, COUNT(retrieval_recall) AS retrieval_n,
               AVG(latency_seconds) AS avg_latency
        FROM eval_cases"""
        + where,
        params,
    ).fetchone()
    metrics = dict(row)
    times = [
        r[0]
        for r in conn.execute(
            "SELECT latency_seconds FROM eval_cases"
            + where
            + " ORDER BY latency_seconds",
            params,
        )
    ]
    metrics["p50"] = percentile(times, 0.50)
    metrics["p95"] = percentile(times, 0.95)
    return metrics


def query_groups(conn):
    # Keep the comparison across all groups even when the user filters one group.
    return [
        dict(r)
        for r in conn.execute("""
        SELECT group_name, COUNT(*) AS n,
               COUNT(CASE WHEN verdict = 'PASS' THEN 1 END) AS passed,
               COUNT(CASE WHEN verdict = 'FAIL' THEN 1 END) AS failed,
               COUNT(CASE WHEN verdict = 'REVIEW' THEN 1 END) AS review,
               100.0 * AVG(CASE WHEN verdict = 'PASS' THEN 1.0 ELSE 0.0 END) AS success_pct,
               AVG(latency_seconds) AS avg_latency
        FROM eval_cases GROUP BY group_name ORDER BY success_pct, group_name
    """)
    ]


def query_usage(conn, group=None):
    where, params = where_group(group, "c.")
    # Aggregate at API-attempt grain. Never count joined rows as tasks.
    rows = conn.execute(
        """
        SELECT a.phase, COUNT(*) AS attempts, SUM(a.success) AS successes,
               COUNT(a.total_tokens) AS known_usage,
               SUM(a.total_tokens) AS reported_tokens
        FROM api_calls AS a JOIN eval_cases AS c ON a.case_id = c.case_id
    """
        + where
        + " GROUP BY a.phase ORDER BY a.phase",
        params,
    )
    found = {r["phase"]: dict(r) for r in rows}
    return [
        found.get(
            p,
            dict(phase=p, attempts=0, successes=0, known_usage=0, reported_tokens=None),
        )
        for p in ("product", "judge")
    ]


def query_cases(conn, group=None, verdict=None):
    conditions, params = [], []
    if group is not None:
        conditions.append("group_name = ?")
        params.append(group)
    if verdict is not None:
        conditions.append("verdict = ?")
        params.append(verdict)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM eval_cases"
            + where
            + " ORDER BY latency_seconds DESC, case_id",
            params,
        )
    ]


def validate_db(conn):
    rows = conn.execute(
        "SELECT run_id, COUNT(*) AS n FROM eval_cases GROUP BY run_id"
    ).fetchall()
    ids = {r[0] for r in conn.execute("SELECT case_id FROM eval_cases")}
    if (
        len(rows) != 1
        or rows[0]["n"] != 40
        or ids != {f"E{i:03d}" for i in range(1, 41)}
    ):
        raise ValueError("需要 import_baseline 导入的单轮完整 40 条评估数据库。")
    if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("API 记录与任务记录的关联存在问题。")
    return rows[0]["run_id"]


def pct(x):
    return "N/A" if x is None else f"{x:.2%}"


def seconds(x):
    return "N/A" if x is None else f"{x:.2f}s"


def number(x):
    return "N/A" if x is None else f"{x:,}"


def render():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Copilot V2 | Evaluation Dashboard", layout="wide")
    st.title("AI User Research Copilot V2")
    st.caption("Evaluation Dashboard · 离线开发评估，不是线上用户行为监控")
    if not DB_PATH.is_file():
        st.error("找不到 evaluation.db。请先在项目目录运行 import_baseline 导入程序。")
        st.code(
            "python3 import_baseline.py evaluation/20261206T050557_715345Z",
            language="bash",
        )
        st.stop()
    try:
        with closing(open_db()) as conn:
            run_id = validate_db(conn)
            groups = query_groups(conn)
            st.sidebar.header("筛选范围")
            group = st.sidebar.selectbox(
                "功能模块",
                [None] + [r["group_name"] for r in groups],
                format_func=lambda v: "全部模块" if v is None else v,
            )
            verdict = st.sidebar.selectbox(
                "明细结果（仅影响底部明细）",
                [None, "FAIL", "PASS", "REVIEW"],
                format_func=lambda v: "全部结果" if v is None else v,
            )
            m = query_metrics(conn, group)
            usage = query_usage(conn, group)
            cases = query_cases(conn, group, verdict)
            slowest = query_cases(conn, group)[:10]
    except (sqlite3.Error, ValueError) as exc:
        st.error(f"数据库读取失败：{exc}")
        st.stop()

    st.caption(f"Run: {run_id} | 当前指标范围：{group or '全部模块'} | {m['n']} 条用例")
    st.subheader("01 任务质量 Quality")
    cols = st.columns(4)
    cols[0].metric("初步任务成功率", pct(m["success_rate"]))
    cols[1].metric("PASS", m["passed"])
    cols[2].metric("FAIL", m["failed"])
    cols[3].metric("REVIEW", m["review"])
    cols = st.columns(4)
    for col, title, key, nkey in zip(
        cols,
        ["路由准确率", "状态准确率", "语义验收通过率", "有据性（Judge）"],
        ["routing_accuracy", "status_accuracy", "semantic_acceptance", "groundedness"],
        ["routing_n", "status_n", "semantic_n", "grounded_n"],
    ):
        col.metric(title, pct(m[key]))
        col.caption(f"适用 n={m[nkey]}")
    cols = st.columns(4)
    for col, title, key, nkey in zip(
        cols,
        [
            "引用准确率 Macro",
            "引用召回率 Macro",
            "检索召回率 Macro",
            "幻觉率代理（Judge）",
        ],
        [
            "citation_precision",
            "citation_recall",
            "retrieval_recall",
            "hallucination_proxy",
        ],
        ["precision_n", "recall_n", "retrieval_n", "grounded_n"],
    ):
        col.metric(title, pct(m[key]))
        col.caption(f"适用 n={m[nkey]}")
    st.caption(
        "NULL 不计入适用指标分母；REVIEW 不计为 PASS；自动评分未经全量人工校准。"
    )

    st.subheader("02 功能模块对比（全量 Baseline）")
    gdf = pd.DataFrame(groups).set_index("group_name")
    left, right = st.columns(2)
    with left:
        st.caption("各模块任务成功率 (%)")
        st.bar_chart(gdf[["success_pct"]])
    with right:
        st.caption("各模块平均响应时间 (s)")
        st.bar_chart(gdf[["avg_latency"]])
    st.dataframe(gdf.reset_index().round(2), use_container_width=True)

    st.subheader("03 效率与资源 Efficiency（当前模块）")
    cols = st.columns(3)
    for col, title, key in zip(
        cols, ["平均响应时间", "P50", "P95"], ["avg_latency", "p50", "p95"]
    ):
        col.metric(title, seconds(m[key]))
    st.caption(
        "产品任务耗时，不含 Judge；P50/P95 使用 eval_runner 的 nearest-rank 算法。"
    )
    if slowest:
        st.caption("耗时最长的 10 条任务（不受明细 Verdict 筛选影响）")
        st.bar_chart(pd.DataFrame(slowest).set_index("case_id")[["latency_seconds"]])
    cols = st.columns(2)
    for col, row in zip(cols, usage):
        with col:
            st.metric(f"{row['phase']} · 已报告 Tokens", number(row["reported_tokens"]))
            st.caption(
                f"API 成功 {row['successes']}/{row['attempts']} · 有 Token 记录 {row['known_usage']}"
            )
    st.dataframe(pd.DataFrame(usage), use_container_width=True)
    st.caption("Token 为服务返回的用量；未报告用量不等于零成本，未换算实际账单。")

    st.subheader("04 Case Explorer · 用例明细")
    st.caption(
        f"当前明细筛选：{group or '全部模块'} / {verdict or '全部结果'} · {len(cases)} 条"
    )
    if not cases:
        st.info("没有符合条件的用例。请调整筛选条件。")
    else:
        fields = [
            "case_id",
            "group_name",
            "question",
            "verdict",
            "latency_seconds",
            "tool_calls",
            "failed_checks",
        ]
        st.dataframe(pd.DataFrame(cases)[fields], use_container_width=True)
        selected = st.selectbox("查看单条用例", [r["case_id"] for r in cases])
        case = next(r for r in cases if r["case_id"] == selected)
        st.write("**用户问题**", case["question"] or "（空输入）")
        st.write(
            "**实际输出**",
            case["answer"]
            if case["answer"] is not None
            else "（该类任务的完整结果请查看原始 results.jsonl）",
        )
        st.write("**Judge 评价**", case["judge_reason"] or "不适用 / 未获得评分")
        st.write("**规则失败**", ", ".join(json.loads(case["failed_checks"])) or "无")
        st.json(
            {
                k: case[k]
                for k in [
                    "verdict",
                    "expected_route",
                    "actual_route",
                    "expected_status",
                    "actual_status",
                    "semantic_ok",
                    "grounded",
                    "citation_precision",
                    "citation_recall",
                    "retrieval_recall",
                    "agent_rounds",
                    "tool_calls",
                    "cache_hits",
                ]
            }
        )
    st.caption(
        "完整候选证据、原文、Trace 及人工复核结论仍需查阅 eval_runner 原始报告；看板不修改评分。"
    )


def check():
    try:
        with closing(open_db()) as conn:
            run_id = validate_db(conn)
            m = query_metrics(conn)
            usage = query_usage(conn)
            print("PASS: 数据库可读，单轮 40 条用例及关联检查通过。")
            print("Run:", run_id)
            print(
                f"PASS={m['passed']} FAIL={m['failed']} REVIEW={m['review']} | Success={pct(m['success_rate'])}"
            )
            print(
                f"Avg={seconds(m['avg_latency'])} P50={seconds(m['p50'])} P95={seconds(m['p95'])}"
            )
            for row in usage:
                print(
                    f"{row['phase']}: {row['attempts']} requests, {number(row['reported_tokens'])} reported tokens"
                )
    except (sqlite3.Error, ValueError) as exc:
        sys.exit(f"检查失败：{exc}")


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        check()
    else:
        render()
