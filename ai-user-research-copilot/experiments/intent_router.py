"""Routing: send different user requests to different workflows.

Run from the existing ai-user-research-copilot project directory:
    python experiments/intent_router.py

Requires the same .env, Chroma collection, and dependencies as bounded_agent.
The model selects a route once. Python executes the selected workflow.
"""

import json
import os
import re

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("找不到 DASHSCOPE_API_KEY，请检查 .env 文件。")

ai_client = OpenAI(
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
db_client = chromadb.PersistentClient(path="./chroma_data")
collection = db_client.get_or_create_collection(name="user_interviews")
if collection.count() == 0:
    raise ValueError("知识库为空。请先确认 chroma_data 中有访谈数据。")

MODEL = "qwen3.7-plus"
ALLOWED_ROUTES = {"feedback_analysis", "id_lookup", "research"}


def route_question(question):
    router_prompt = """
你是 AI User Research Copilot 的任务路由器。
只做一件事：判断用户的问题应该进入哪个工作流。

可选 route 只能是：
1. feedback_analysis：用户给出一条新的反馈原文，要求分析痛点或分类。
2. id_lookup：用户明确要求查看某个 interview_数字 或 feedback_编号 的原文。
3. research：用户要求汇总、比较或研究已有访谈中的某个主题。

判断规则：
- 只提到“退款”“登录”等主题，不代表用户提供了新的反馈。
- 例如“退款体验的核心问题是什么？”应选 research。
- 例如“分析这条反馈：退款入口太难找”应选 feedback_analysis。
- 例如“查看 interview_004 的原文”应选 id_lookup。
- 不要虚构访谈 ID。

只输出 JSON 对象：
{
  "route": "research",
  "reason": "一句话解释选择原因",
  "payload": "用户真正想分析的文本或问题"
}
"""
    response = ai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": router_prompt},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
    )

    decision = json.loads(response.choices[0].message.content)
    if not isinstance(decision, dict):
        raise ValueError("Router 没有返回 JSON 对象。")

    route = decision.get("route")
    if route not in ALLOWED_ROUTES:
        raise ValueError(f"Router 返回了不允许的路线：{route}")

    payload = decision.get("payload")
    if not isinstance(payload, str) or not payload.strip():
        payload = question

    return {
        "route": route,
        "reason": str(decision.get("reason", "")),
        "payload": payload.strip(),
    }


def feedback_analysis_workflow(feedback):
    prompt = """
你是一名用户研究助手。分析用户提供的单条反馈。
只能根据原文识别痛点；不要编造证据。
只输出 JSON：
{
  "issues": [
    {
      "pain_point": "痛点概括",
      "category": "Navigation",
      "severity": "Medium",
      "evidence": "直接摘录的原文"
    }
  ]
}
category 只能是 Navigation、Performance、Information、Functionality、Usability、Other。
severity 只能是 High、Medium、Low。
没有明确痛点时，issues 返回空列表。
"""
    response = ai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": feedback},
        ],
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    if not isinstance(result, dict) or not isinstance(result.get("issues"), list):
        raise ValueError("反馈分析没有返回合法的 issues 列表。")
    return result


def id_lookup_workflow(original_question):
    # Read the ID from the user's original text, not from an LLM guess.
    match = re.search(
        r"(?<![A-Za-z0-9_])(?:interview_\d+|feedback_[A-Za-z0-9]+)(?![A-Za-z0-9_])",
        original_question,
    )
    if not match:
        return {"found": False, "message": "请在问题中提供准确的访谈 ID。"}

    interview_id = match.group(0)
    result = collection.get(ids=[interview_id], include=["documents", "metadatas"])
    if not result["ids"]:
        return {"found": False, "message": f"没有找到 {interview_id}"}

    return {
        "found": True,
        "id": result["ids"][0],
        "text": result["documents"][0],
        "source": (result["metadatas"][0] or {}).get("source", "Unknown"),
    }


def research_workflow(question):
    embedding_response = ai_client.embeddings.create(
        model="text-embedding-v4",
        input=[question],
        dimensions=1024,
        encoding_format="float",
    )
    query_vector = embedding_response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(5, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    records = []
    for record_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        records.append(
            {
                "id": record_id,
                "text": document,
                "source": (metadata or {}).get("source", "Unknown"),
                "distance": round(float(distance), 4),
            }
        )

    context = "\n\n".join(f"ID: {r['id']}\n原文: {r['text']}" for r in records)
    response = ai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是用户研究助手。只能依据给出的访谈原文回答。"
                    "先判断候选内容是否真正与问题相关，不要因为被检索到就视为证据。"
                    "每个事实性结论标注真实访谈 ID；证据不足时明确说明，"
                    "不要编造用户反馈、人数或比例。产品建议必须标为待验证建议。"
                ),
            },
            {
                "role": "user",
                "content": f"研究问题：{question}\n\n候选访谈（可能有不相关内容）：\n{context}",
            },
        ],
    )
    return {
        "answer": response.choices[0].message.content,
        "retrieved_candidates": records,
    }


def dispatch(question, decision):
    route = decision["route"]
    if route == "feedback_analysis":
        return feedback_analysis_workflow(decision["payload"])
    elif route == "id_lookup":
        return id_lookup_workflow(question)
    elif route == "research":
        return research_workflow(decision["payload"])
    else:
        raise ValueError(f"不支持的路线：{route}")


if __name__ == "__main__":
    question = input("\n请输入你的问题：").strip()
    if not question:
        raise ValueError("问题不能为空。")

    decision = route_question(question)
    print("\n========== Router 决策 ==========")
    print(json.dumps(decision, ensure_ascii=False, indent=2))

    result = dispatch(question, decision)
    print("\n========== Workflow 结果 ==========")
    print(json.dumps(result, ensure_ascii=False, indent=2))
