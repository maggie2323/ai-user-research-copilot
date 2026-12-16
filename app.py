import json
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

client = None

if api_key:
    client = OpenAI(
        api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )


system_prompt = """
你是一名专业、严谨的用户研究分析师。

你的任务是帮助产品经理从用户反馈中
识别所有独立的产品痛点。

分析原则：

1. 一条反馈可能包含多个不同的痛点。
2. 每个独立痛点都需要单独提取。
3. 不要遗漏明确表达的问题。
4. 不要把两个不同的问题合并。
5. 不要把同一个问题重复拆分。
6. 只根据用户原话分析，不要编造事实。
7. 每个痛点都必须提供对应的原始证据。
8. 严格按照要求的 JSON 格式输出。
"""


def build_prompt(feedback):

    return f"""
请分析下面的用户反馈，识别其中所有独立的产品痛点。

每个痛点需要包含四个字段：

pain_point：
用一句简洁的话描述具体问题。

category：
只能从以下类别中选择：

Navigation：
入口难找、导航路径复杂、功能位置不明显。

Performance：
页面加载慢、响应延迟、性能问题。

Information：
状态、流程、时间或重要信息不清楚。

Functionality：
功能无法使用、功能失败或功能缺失。

Usability：
操作困难、交互复杂、使用不方便。

Other：
其他无法归类的产品问题。


Severity 判断规则：

High：
有明确证据表明用户无法完成核心任务。

Medium：
用户完成任务存在明显阻碍，
或者缺少重要信息。

Low：
轻微体验问题，不明显影响任务完成。


Evidence 规则：

1. 必须直接引用用户原话。
2. 不得改写或编造原始证据。
3. 每个痛点需要对应自己的证据。


多痛点分析规则：

1. 如果反馈包含两个独立问题，输出两个。
2. 如果包含三个独立问题，输出三个。
3. 如果只有一个问题，只输出一个。
4. 如果没有明确的产品问题，返回空数组。
5. 不要为了增加数量而强行拆分。


输出格式：

请严格返回以下 JSON 结构：

{{
    "issues": [
        {{
            "pain_point": "...",
            "category": "...",
            "severity": "...",
            "evidence": "..."
        }}
    ]
}}


用户反馈：

{feedback}
"""


def analyze_feedback(feedback):

    response = client.chat.completions.create(
        model="qwen3.7-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_prompt(feedback)},
        ],
        response_format={"type": "json_object"},
    )

    ai_response = response.choices[0].message.content

    if not ai_response:
        raise ValueError("AI 没有返回内容")

    result = json.loads(ai_response)

    return result


st.set_page_config(
    page_title="AI User Research Copilot", page_icon="🔎", layout="centered"
)

st.title("🔎 AI User Research Copilot")

st.caption("AI-powered Customer Insight Analysis")

st.write(
    "输入用户反馈，AI 将识别其中的多个独立痛点，并提取对应的分类、严重程度和原始证据。"
)

st.divider()


st.subheader("User Feedback")

feedback = st.text_area(
    "Enter customer feedback:",
    value=("我找了半天才找到退款入口，进去之后也不知道钱什么时候能退回，真的很烦。"),
    height=150,
)


if st.button("✨ Analyze Feedback", type="primary"):
    if not feedback.strip():
        st.warning("请先输入用户反馈。")

    elif not api_key:
        st.error("没有找到 DASHSCOPE_API_KEY，请检查 .env 文件。")

    else:
        try:
            with st.spinner("AI 正在分析用户反馈..."):
                result = analyze_feedback(feedback)

            issues = result.get("issues") if isinstance(result, dict) else None

            required_fields = ["pain_point", "category", "severity", "evidence"]

            if not isinstance(issues, list):
                st.error("AI 返回的数据结构不正确，请重新分析。")

            elif not all(
                isinstance(issue, dict)
                and all(isinstance(issue.get(field), str) for field in required_fields)
                for issue in issues
            ):
                st.error("AI 返回的痛点字段不完整，请重新分析。")

            else:
                st.success("Analysis Complete!")

                st.subheader("AI Analysis Result")

                st.metric(label="Identified Pain Points", value=len(issues))

                st.divider()

                if not issues:
                    st.info("没有识别到明确的产品痛点。")

                for index, issue in enumerate(issues, start=1):
                    st.markdown(f"### Pain Point {index}")

                    st.markdown("**Core Pain Point**")

                    st.write(issue["pain_point"])

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Category**")

                        st.write(issue["category"])

                    with col2:
                        st.markdown("**Severity**")

                        st.write(issue["severity"])

                    st.markdown("**Original Evidence**")

                    st.info(issue["evidence"])

                    # 检查证据是否真的来自原文
                    if issue["evidence"] not in feedback:
                        st.warning("该证据未能与原始反馈逐字匹配，请人工核对。")

                    st.divider()

                with st.expander("View JSON Data"):
                    st.json(result)

        except json.JSONDecodeError:
            st.error("AI 返回的内容不是有效 JSON，请重试。")

        except Exception as e:
            st.error("分析失败，请检查网络、API 额度或模型权限。")

            st.caption(f"错误类型：{type(e).__name__}")
