import json
import os
import uuid

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

st.set_page_config(
    page_title="AI User Research Copilot V1", page_icon="🔎", layout="wide"
)
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    st.error("找不到 DASHSCOPE_API_KEY，请检查 .env 文件。")
    st.stop()

ai_client = OpenAI(
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
db_client = chromadb.PersistentClient(path="./chroma_data")
collection = db_client.get_or_create_collection(name="user_interviews")


def embed_text(text):
    """把文本转换成 1024 维向量。"""
    response = ai_client.embeddings.create(
        model="text-embedding-v4",
        input=[text],
        dimensions=1024,
        encoding_format="float",
    )
    return response.data[0].embedding


def analyze_feedback(feedback):
    """从单条反馈中提取多个痛点。"""
    system_prompt = """
你是一名 AI 用户研究助手。仅根据用户原文提取独立痛点。
分类只能是 Navigation、Performance、Information、Functionality、Usability、Other。
严重程度只能是 High、Medium、Low。
evidence 必须直接复制用户反馈中的原文，不得编造。
如果没有明确痛点，返回空 issues。
只输出 JSON，格式：
{
  "issues": [
    {
      "pain_point": "痛点描述",
      "category": "Navigation",
      "severity": "Medium",
      "evidence": "用户原话"
    }
  ]
}
"""
    response = ai_client.chat.completions.create(
        model="qwen3.7-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": feedback},
        ],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content)
    if not isinstance(data, dict) or not isinstance(data.get("issues"), list):
        raise ValueError("Qwen 没有返回符合要求的 issues 列表")
    return data["issues"]


def retrieve(question, max_sources, use_threshold, threshold):
    """先检索候选证据，再按可选阈值过滤，并限制上下文数量。"""
    query_vector = embed_text(question)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(20, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    candidates = []
    for record_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        candidates.append(
            {
                "id": record_id,
                "text": document,
                "source": (metadata or {}).get("source", "Unknown"),
                "distance": float(distance),
            }
        )

    passed = [
        item
        for item in candidates
        if not use_threshold or item["distance"] <= threshold
    ]
    selected = passed[:max_sources]
    return candidates, passed, selected


def generate_insights(question, selected):
    """只基于选中的原始证据生成带引用的研究洞察。"""
    context = "\n\n".join(
        f"访谈ID：{item['id']}\n来源：{item['source']}\n原文：{item['text']}"
        for item in selected
    )
    system_prompt = """
你是一名企业用户研究分析助手。
1. 只能根据提供的访谈回答问题，不编造事实、人数或百分比。
2. 尽量综合多个反馈的共同主题，不要机械地一条访谈改写成一条结论。
3. 每条 insight 必须有 source_ids，且只能引用提供的访谈ID。
4. product_opportunity 是待验证的产品改进假设，不是用户已经提出的事实。
5. 如果某个问题或子主题缺乏证据，把它写进 unanswered_topics，不要编造答案。
6. 如果全部没有足够证据，findings 返回空列表。
7. 只输出 JSON：
{
  "findings": [
    {
      "insight": "综合洞察",
      "source_ids": ["interview_001"],
      "product_opportunity": "待验证的产品机会"
    }
  ],
  "unanswered_topics": []
}
"""
    response = ai_client.chat.completions.create(
        model="qwen3.7-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"原始访谈：\n{context}\n\n研究问题：{question}",
            },
        ],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content)
    if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
        raise ValueError("Qwen 没有返回符合要求的 findings 列表")
    return data


st.title("🔎 AI User Research Copilot V1")
st.caption("反馈分析 · Chroma 知识库 · RAG 研究问答 · 原始证据")
st.write(f"当前知识库：{collection.count()} 条反馈")

tab_feedback, tab_research = st.tabs(["📝 反馈分析与录入", "🔍 研究问答与证据"])

with tab_feedback:
    st.subheader("分析并保存用户反馈")
    feedback = st.text_area(
        "用户反馈原文（一次录入一条）",
        placeholder="例如：退款入口太难找了，而且提交后完全看不到处理进度。",
        height=120,
    )
    source_name = st.text_input("来源", value="Manual Feedback")
    left, right = st.columns(2)

    with left:
        if st.button("① 分析痛点", use_container_width=True):
            if not feedback.strip():
                st.warning("请先输入用户反馈。")
            else:
                try:
                    with st.spinner("Qwen 正在分析..."):
                        issues = analyze_feedback(feedback.strip())
                    st.session_state["v1_analysis"] = {
                        "feedback": feedback,
                        "issues": issues,
                    }
                except Exception as exc:
                    st.error(f"分析失败：{type(exc).__name__}")

    with right:
        if st.button("② 保存原始反馈到知识库", use_container_width=True):
            if not feedback.strip():
                st.warning("请先输入用户反馈。")
            else:
                try:
                    with st.spinner("正在生成 Embedding 并保存..."):
                        record_id = "feedback_" + uuid.uuid4().hex
                        collection.add(
                            ids=[record_id],
                            documents=[feedback.strip()],
                            embeddings=[embed_text(feedback.strip())],
                            metadatas=[
                                {
                                    "source": source_name.strip() or "Manual Feedback",
                                    "topic": "Uncategorized",
                                }
                            ],
                        )
                    st.success(f"已保存！ID：{record_id}")
                    st.write(f"知识库现在有 {collection.count()} 条反馈。")
                except Exception as exc:
                    st.error(f"保存失败：{type(exc).__name__}")

    previous_analysis = st.session_state.get("v1_analysis")
    if previous_analysis and previous_analysis["feedback"] == feedback:
        st.markdown("#### 痛点分析结果")
        if not previous_analysis["issues"]:
            st.info("没有识别到明确痛点。")
        for i, issue in enumerate(previous_analysis["issues"], start=1):
            if not isinstance(issue, dict):
                continue
            st.write(f"**痛点 {i}：** {issue.get('pain_point', '未提供')}")
            st.write(
                f"分类：{issue.get('category', '未知')} ｜ "
                f"严重程度：{issue.get('severity', '未知')}"
            )
            evidence = issue.get("evidence", "")
            st.write("原文证据：", evidence)
            if (
                not isinstance(evidence, str)
                or evidence not in feedback
                or not evidence
            ):
                st.warning("该证据不是输入原文中的完整子串，请人工核查。")
            st.divider()

    st.caption(
        "V1 将每次录入的反馈作为一条文档保存；暂未实现自动 Chunking 或重复反馈检测。"
    )

with tab_research:
    st.subheader("从历史反馈中生成有证据的研究洞察")
    if collection.count() == 0:
        st.info(
            "知识库为空。请先运行 experiments/seed_interviews.py，或在左侧录入一条反馈。"
        )
    else:
        question = st.text_input(
            "产品经理的问题",
            value="退款和登录分别有哪些问题？",
        )
        max_sources = st.slider(
            "最多送入 Qwen 的证据条数（Top-K 上限）",
            min_value=1,
            max_value=min(10, collection.count()),
            value=min(5, collection.count()),
        )
        use_threshold = st.checkbox("启用 Distance Threshold（实验性过滤）")
        threshold = None
        if use_threshold:
            threshold = st.number_input(
                "最大允许 Distance（不是百分比，数值需校准）",
                min_value=0.0,
                max_value=3.0,
                value=0.90,
                step=0.05,
            )

        if st.button("生成研究洞察", type="primary"):
            if not question.strip():
                st.warning("请输入研究问题。")
            else:
                try:
                    with st.spinner("正在检索证据并生成洞察..."):
                        candidates, passed, selected = retrieve(
                            question.strip(), max_sources, use_threshold, threshold
                        )
                        answer = (
                            generate_insights(question.strip(), selected)
                            if selected
                            else None
                        )
                    st.session_state["v1_qa"] = {
                        "question": question.strip(),
                        "candidates": candidates,
                        "passed_count": len(passed),
                        "selected": selected,
                        "answer": answer,
                        "threshold": threshold,
                        "use_threshold": use_threshold,
                        "max_sources": max_sources,
                    }
                except Exception as exc:
                    st.error(f"研究问答失败：{type(exc).__name__}")

    qa = st.session_state.get("v1_qa")
    if qa:
        st.markdown("#### 最近一次研究结果")
        st.caption(f"研究问题：{qa['question']}")
        if not qa["selected"]:
            st.warning(
                "当前筛选条件下没有证据进入模型；这不代表整个知识库没有相关资料。"
            )
        else:
            answer = qa["answer"]
            source_map = {item["id"]: item for item in qa["selected"]}
            valid_count = 0
            for finding in answer["findings"]:
                if not isinstance(finding, dict):
                    continue
                insight = finding.get("insight")
                source_ids = finding.get("source_ids", [])
                if not isinstance(insight, str) or not insight.strip():
                    continue
                if (
                    not isinstance(source_ids, list)
                    or not source_ids
                    or not all(
                        isinstance(sid, str) and sid in source_map for sid in source_ids
                    )
                ):
                    st.warning("发现缺失或无效的引用 ID，已跳过一条结论。")
                    continue

                valid_count += 1
                st.write(f"**Insight {valid_count}：** {insight}")
                opportunity = finding.get("product_opportunity")
                if isinstance(opportunity, str) and opportunity.strip():
                    st.write("待验证的产品机会：", opportunity)
                for sid in dict.fromkeys(source_ids):
                    item = source_map[sid]
                    with st.expander(f"证据：{sid} ｜ {item['source']}"):
                        st.write(item["text"])
                st.divider()

            if valid_count == 0:
                st.info("没有得到带有效引用的研究结论。")
            unanswered = answer.get("unanswered_topics", [])
            if isinstance(unanswered, list) and unanswered:
                st.write("**尚缺乏证据的主题（模型自报，需核查）：**")
                for topic in unanswered:
                    if isinstance(topic, str):
                        st.write("-", topic)

        with st.expander("🔧 Retrieval & Generation Debug"):
            st.write("候选记录数：", len(qa["candidates"]))
            st.write("通过阈值的记录数：", qa["passed_count"])
            st.write("实际送入模型的记录数：", len(qa["selected"]))
            st.write("Top-K 上限：", qa["max_sources"])
            if qa["use_threshold"]:
                st.write("Distance Threshold：", qa["threshold"])
            selected_ids = {item["id"] for item in qa["selected"]}
            st.dataframe(
                [
                    {
                        "ID": item["id"],
                        "Distance": round(item["distance"], 4),
                        "已选入上下文": item["id"] in selected_ids,
                        "来源": item["source"],
                        "原始反馈": item["text"],
                    }
                    for item in qa["candidates"]
                ],
                use_container_width=True,
                hide_index=True,
            )
            if qa["answer"] is not None:
                st.write("Qwen 原始 JSON：")
                st.json(qa["answer"])
            st.caption("引用 ID 存在不代表结论一定得到证据支持，仍需人工核查。")
