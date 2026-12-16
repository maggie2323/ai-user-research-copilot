"""app_v21 UX prototype. Reuses app_v2's task logic; no token streaming.
Run from project directory: python3 -m streamlit run app_v21.py
Offline tests: python3 app_v21.py --self-test
"""

import json
import sys
import time
import uuid
from copy import deepcopy

from app_v2 import (
    CATEGORIES,
    SEVERITIES,
    InvalidOutput,
    RealServices,
    ServiceError,
    run_task,
    save_approved,
)

EXAMPLES = {
    "研究退款体验": "退款体验的核心问题是什么？",
    "比较两个主题": "分别研究订单页面的加载速度和搜索筛选体验，再比较这两类问题。",
    "查看原始访谈": "查看 interview_004 的原文",
    "分析新反馈": "分析这条新反馈：我找了很久才找到退款入口，操作特别麻烦。",
}
ROUTE_NAMES = {
    "research": "已有访谈研究",
    "agent": "多步骤研究",
    "id_lookup": "原文查询",
    "feedback_analysis": "新反馈分析",
    "clarify": "需要明确任务",
}
STATUS_NAMES = {
    "success": "已返回结果",
    "pending_review": "待人工审核",
    "no_issues": "未识别到明确痛点",
    "no_evidence": "证据不足",
    "not_found": "未找到访谈",
    "clarify": "需要明确任务",
    "invalid_input": "输入需要修改",
    "invalid_output": "输出校验未通过",
    "service_error": "服务异常",
}
NEXT_STEPS = {
    "no_evidence": "调整问题，或在原始反馈录入中补充相关资料。",
    "not_found": "检查访谈 ID 是否正确。",
    "clarify": "本工具支持已有访谈研究、跨主题比较、原文查询和新反馈分析。请从示例中选择或改写任务。",
    "invalid_input": "请检查输入，补充必要信息后再执行。",
    "invalid_output": "可以重新生成；未通过校验的输出不会作为研究成果展示。",
    "service_error": "请检查网络、服务配置或额度，稍后重新尝试。",
    "no_issues": "这不代表所有用户都没有问题；可以继续分析其他反馈。",
}


class ProgressServices:
    """Decorator: report real service entry points, delegate without changing outputs."""

    def __init__(self, base, emit):
        self.base, self.emit = base, emit
        self.agent_round = 0
        self.searches = 0

    def chat_json(self, system, user):
        self.emit(
            "识别任务类型" if "路由器" in system else "分析新反馈（生成待审核草稿）"
        )
        return self.base.chat_json(system, user)

    def search(self, query, top_k=5):
        self.searches += 1
        self.emit(f"检索相关访谈（第 {self.searches} 次实际检索）")
        records = self.base.search(query, top_k)
        self.emit(f"本次检索返回 {len(records)} 条候选访谈，尚不代表有效证据")
        return records

    def lookup(self, interview_id):
        self.emit("按 ID 查询访谈原文")
        return self.base.lookup(interview_id)

    def agent_message(self, messages):
        self.agent_round += 1
        self.emit(f"Agent 规划工具调用（第 {self.agent_round} 轮）")
        return self.base.agent_message(messages)

    def generate_research(self, question, records):
        self.emit("综合候选证据，生成研究结果")
        raw = self.base.generate_research(question, records)
        self.emit("模型返回内容，正在进行输出格式与引用 ID 校验")
        return raw


def can_regenerate(task, review):
    if not task:
        return False
    status = task["result"]["status"]
    if not task.get("decision"):
        return status in {"invalid_output", "service_error"}
    route = task["decision"]["route"]
    if route == "feedback_analysis":
        return (status == "pending_review" and review == "rejected") or status in {
            "invalid_output",
            "service_error",
        }
    return route in {"research", "agent", "id_lookup"} and status in {
        "success",
        "no_evidence",
        "not_found",
        "invalid_output",
        "service_error",
    }


def is_pending(task, review):
    return bool(
        task and task["result"]["status"] == "pending_review" and review == "pending"
    )


def cited_records(result):
    ids = set(result.get("evidence_ids", []))
    return [r for r in result.get("candidates", []) if r["id"] in ids]


def execute(question, services, emit):
    start = time.perf_counter()
    task = run_task(question, ProgressServices(services, emit))
    emit(
        "本次执行已结束："
        + STATUS_NAMES.get(task["result"]["status"], task["result"]["status"])
    )
    return task, time.perf_counter() - start


def ui():
    import streamlit as st

    st.set_page_config(page_title="Research Copilot | UX prototype", layout="wide")
    st.title("AI User Research Copilot")
    st.caption("UX 优化版｜基于 V2 任务逻辑，离线研究工作台")
    try:
        services = RealServices()
        st.sidebar.metric("知识库记录数", services.count())
    except (ServiceError, ImportError) as exc:
        st.error(
            str(exc)
            if isinstance(exc, ServiceError)
            else "缺少项目依赖，请检查虚拟环境。"
        )
        st.stop()
    st.sidebar.markdown("**能力与边界**")
    st.sidebar.write(
        "基于已有访谈研究、跨主题比较、原文查询、新反馈分析。不能替代真实用户调研。"
    )
    st.sidebar.caption(
        "Agent 上限：4 轮 / 6 次工具请求。结果仅为研究辅助，不代表总体用户统计。"
    )
    s = st.session_state
    task_tab, data_tab = st.tabs(["研究工作台", "原始反馈录入"])
    with task_tab:
        pending = is_pending(s.get("ux_task"), s.get("ux_review"))
        st.subheader("你想研究什么？")
        st.caption("输入研究问题，或选择示例。新反馈分析需要人工批准后才保存成果。")
        example = st.selectbox("任务示例", list(EXAMPLES), disabled=pending)

        def fill_example():
            s["ux_question"] = EXAMPLES[example]

        st.button("填入示例", on_click=fill_example, disabled=pending)
        question = st.text_area(
            "研究任务",
            key="ux_question",
            height=110,
            disabled=pending,
            placeholder="例如：退款体验的核心问题是什么？",
        )
        if pending:
            st.info(
                "当前有待审核草稿。请先批准或拒绝，再执行新任务，避免丢失编辑内容。"
            )
        a, b = st.columns(2)
        run_new = a.button("执行任务", type="primary", disabled=pending)
        regen = b.button(
            "重新生成上次任务",
            disabled=not can_regenerate(s.get("ux_task"), s.get("ux_review")),
        )
        if s.get("ux_last_question"):
            st.caption(
                "重新生成将使用上次实际执行的问题（不是当前编辑框），会产生新的 API 请求；不会自动保存成果。"
            )
        if run_new or regen:
            q = s["ux_last_question"] if regen else question
            if not q.strip():
                st.warning("请输入研究任务后再执行。")
            else:
                # Preserve one prior result for comparison; only in current session.
                if s.get("ux_task"):
                    s["ux_previous"] = {
                        "question": s["ux_last_question"],
                        "task": deepcopy(s["ux_task"]),
                        "review": s.get("ux_review"),
                        "elapsed": s.get("ux_elapsed"),
                        "saved": deepcopy(s.get("ux_saved"))
                        if s.get("ux_review") == "approved"
                        else None,
                    }
                events = []
                with st.status("正在执行任务…", expanded=True) as progress:

                    def emit(message):
                        events.append(message)
                        progress.write(message)
                        progress.update(label=message)

                    task, elapsed = execute(q, services, emit)
                    status = task["result"]["status"]
                    progress.update(
                        label=f"{STATUS_NAMES.get(status, status)} · {elapsed:.1f}s",
                        state="error"
                        if status in {"service_error", "invalid_output"}
                        else "complete",
                        expanded=False,
                    )
                s["ux_task"], s["ux_elapsed"], s["ux_events"] = task, elapsed, events
                s["ux_last_question"], s["ux_review"], s["ux_run_id"] = (
                    q,
                    "pending",
                    uuid.uuid4().hex,
                )
                st.rerun()
        task = s.get("ux_task")
        if task:
            result, decision = task["result"], task["decision"]
            status = result["status"]
            st.divider()
            st.subheader("研究结果")
            st.text(s["ux_last_question"])
            review = s.get("ux_review")
            label = (
                {"approved": "已批准并保存", "rejected": "已拒绝，未保存"}.get(
                    review, STATUS_NAMES.get(status, status)
                )
                if status == "pending_review"
                else STATUS_NAMES.get(status, status)
            )
            st.caption(
                f"{ROUTE_NAMES.get((decision or {}).get('route'), '未路由')} ｜ {label} ｜ 本次执行 {s['ux_elapsed']:.1f}s"
            )
            if result.get("notice"):
                st.warning(result["notice"] + " 可以缩小研究范围后重新尝试。")
            if status == "success":
                if "record" in result:
                    record = result["record"]
                    st.markdown("**访谈原文**")
                    st.caption(f"{record['id']} · {record.get('source', 'Unknown')}")
                    st.text(record["text"])
                else:
                    st.markdown("**AI 研究分析**")
                    st.write(result["answer"])
                    evidence = cited_records(result)
                    st.markdown(f"**引用的原始证据（{len(evidence)} 条）**")
                    for r in evidence:
                        with st.expander(
                            f"{r['id']} · {r.get('source', 'Unknown')}", expanded=True
                        ):
                            st.text(r["text"])
                    st.caption(
                        "以上为现有访谈中的定性分析；引用数量不等于正确率或用户占比。请核对原文与结论。"
                    )
            elif status == "pending_review":
                st.markdown("**原始反馈**")
                st.text(result["feedback"])
                if review == "pending":
                    st.info(
                        "AI 草稿尚未保存。请核对证据，编辑后批准，或拒绝。严重程度是初步判断。"
                    )
                    run_id = s["ux_run_id"]
                    edited = []
                    with st.form("review_" + run_id):
                        for i, issue in enumerate(result["issues"]):
                            st.markdown(f"**痛点 {i + 1}**")
                            pain = st.text_input(
                                "痛点描述",
                                issue["pain_point"],
                                key=f"{run_id}_pain_{i}",
                            )
                            category = st.selectbox(
                                "分类",
                                CATEGORIES,
                                index=CATEGORIES.index(issue["category"]),
                                key=f"{run_id}_cat_{i}",
                            )
                            severity = st.selectbox(
                                "严重程度",
                                SEVERITIES,
                                index=SEVERITIES.index(issue["severity"]),
                                key=f"{run_id}_sev_{i}",
                            )
                            st.text("原文证据：" + issue["evidence"])
                            edited.append(
                                {
                                    "pain_point": pain,
                                    "category": category,
                                    "severity": severity,
                                    "evidence": issue["evidence"],
                                }
                            )
                        x, y = st.columns(2)
                        approve = x.form_submit_button("批准并保存", type="primary")
                        reject = y.form_submit_button("拒绝，不保存")
                    if approve:
                        try:
                            s["ux_saved"] = save_approved(
                                result["feedback"], edited, result["issues"]
                            )
                            s["ux_review"] = "approved"
                            st.rerun()
                        except (InvalidOutput, OSError) as exc:
                            st.error(
                                "保存失败："
                                + (
                                    str(exc)
                                    if isinstance(exc, InvalidOutput)
                                    else "无法写入成果文件。"
                                )
                            )
                    if reject:
                        s["ux_review"] = "rejected"
                        st.rerun()
                elif review == "approved":
                    st.success("已批准并保存。以下为实际保存的成果。")
                    for issue in s["ux_saved"]["issues"]:
                        st.text(
                            f"{issue['pain_point']} ｜ {issue['category']} ｜ {issue['severity']}"
                        )
                        st.text("原文证据：" + issue["evidence"])
                else:
                    st.info("已拒绝，未保存。可以重新生成草稿或开始新任务。")
            else:
                msg = result.get("message", STATUS_NAMES.get(status, status))
                if status in {"service_error", "invalid_output"}:
                    st.error(msg)
                elif status == "no_issues":
                    st.info(msg)
                else:
                    st.warning(msg)
                if status in NEXT_STEPS:
                    st.write("下一步：" + NEXT_STEPS[status])
            with st.expander("本次执行阶段与技术详情"):
                for event in s["ux_events"]:
                    st.text(event)
                st.json(decision)
                st.json(task["trace"])
                if result.get("candidates"):
                    st.caption("所有候选访谈（不等于有效引用）")
                    st.json(result["candidates"])
            if s.get("ux_previous"):
                previous = s["ux_previous"]
                with st.expander("上一轮结果（仅本次会话，不是持久化历史）"):
                    st.text(previous["question"])
                    prior_result = previous["task"]["result"]
                    prior_status = prior_result["status"]
                    prior_label = (
                        {"approved": "已批准并保存", "rejected": "已拒绝，未保存"}.get(
                            previous["review"],
                            STATUS_NAMES.get(prior_status, prior_status),
                        )
                        if prior_status == "pending_review"
                        else STATUS_NAMES.get(prior_status, prior_status)
                    )
                    st.caption(f"{prior_label} ｜ {previous['elapsed']:.1f}s")
                    st.json(
                        previous["saved"]
                        if previous["saved"] is not None
                        else prior_result
                    )
    with data_tab:
        st.subheader("录入原始反馈")
        st.caption(
            "此操作会向现有 Chroma 知识库添加记录，可能改变评估基准；不等于批准研究成果。"
        )
        raw = st.text_area("原始反馈", key="ux_raw")
        source = st.text_input("来源", value="Manual Feedback", key="ux_source")
        if st.button(
            "确认录入原始反馈",
            disabled=is_pending(s.get("ux_task"), s.get("ux_review")),
        ):
            if not raw.strip():
                st.warning("请输入原始反馈。")
            else:
                try:
                    with st.spinner("正在录入原始反馈…"):
                        i = services.add_feedback(raw.strip(), source.strip())
                    st.success(f"已录入：{i}。知识库记录数将在下次页面刷新时更新。")
                except ServiceError as exc:
                    st.error(str(exc))


def self_test():
    record = {"id": "interview_001", "text": "退款入口难找", "source": "Test"}

    class Fake:
        def chat_json(self, system, user):
            return json.dumps({"route": "research", "reason": "test", "payload": user})

        def search(self, q, k):
            return [record]

        def generate_research(self, q, records):
            return json.dumps(
                {
                    "answer": "退款入口难找",
                    "has_evidence": True,
                    "evidence_ids": [record["id"]],
                }
            )

    events = []
    task, elapsed = execute("退款问题", Fake(), events.append)
    assert task == run_task("退款问题", Fake()) and elapsed >= 0
    assert (
        len(events) == 6
        and "校验" in events[-2]
        and task["result"]["status"] == "success"
    )
    print("PASS real stage hooks / unchanged V2 output")
    assert cited_records(task["result"]) == [record]
    assert cited_records({"candidates": [record], "evidence_ids": []}) == []
    print("PASS cited evidence filter")

    class Empty(Fake):
        def search(self, q, k):
            return []

        def generate_research(self, q, records):
            raise AssertionError("must not generate")

    events = []
    task, _ = execute("物流问题", Empty(), events.append)
    assert task["result"]["status"] == "no_evidence" and not any(
        "综合候选" in e for e in events
    )
    print("PASS no evidence / no fake generation stage")
    draft = {
        "decision": {"route": "feedback_analysis"},
        "result": {"status": "pending_review"},
    }
    assert is_pending(draft, "pending") and not can_regenerate(draft, "pending")
    assert not can_regenerate(draft, "approved") and can_regenerate(draft, "rejected")
    assert can_regenerate(task, "pending") and not can_regenerate(None, "pending")
    assert can_regenerate(
        {"decision": None, "result": {"status": "service_error"}}, "pending"
    )
    print("PASS review and regeneration guard")

    class Bad(Fake):
        def generate_research(self, q, records):
            return "{bad"

    events = []
    task, _ = execute("退款问题", Bad(), events.append)
    assert (
        task["result"]["status"] == "invalid_output"
        and sum("综合候选" in e for e in events) == 2
    )
    print("PASS invalid output / real regeneration stages")

    class Broken(Fake):
        def search(self, q, k):
            raise ServiceError("test")

    task, _ = execute("退款问题", Broken(), lambda x: None)
    assert task["result"]["status"] == "service_error" and can_regenerate(
        task, "pending"
    )
    print("PASS service failure / retry available")
    print("6/6 offline UX logic checks passed; no API, no KB or approval writes.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        ui()
