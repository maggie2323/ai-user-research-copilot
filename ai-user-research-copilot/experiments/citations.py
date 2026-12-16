import json
import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

if not api_key:
    raise ValueError("找不到 DASHSCOPE_API_KEY")

ai_client = OpenAI(
    api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)


db_client = chromadb.PersistentClient(path="./chroma_data")

collection = db_client.get_or_create_collection(name="user_interviews")

if collection.count() == 0:
    raise ValueError("数据库为空，请先运行 experiments/seed_interviews.py")


question = input("\n请输入用户研究问题：").strip()

if not question:
    raise ValueError("问题不能为空")


embedding_response = ai_client.embeddings.create(
    model="text-embedding-v4",
    input=[question],
    dimensions=1024,
    encoding_format="float",
)

query_vector = embedding_response.data[0].embedding


results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(3, collection.count()),
    include=["documents", "metadatas"],
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]
ids = results["ids"][0]


source_map = {}
context_parts = []

for index, (document, metadata, record_id) in enumerate(
    zip(documents, metadatas, ids), start=1
):
    source_id = f"S{index}"

    source_map[source_id] = {
        "record_id": record_id,
        "source": metadata.get("source", "Unknown"),
        "text": document,
    }

    context_parts.append(
        f"[{source_id}]\n"
        f"访谈ID：{record_id}\n"
        f"来源：{metadata.get('source', 'Unknown')}\n"
        f"原始反馈：{document}"
    )

context = "\n\n".join(context_parts)


system_prompt = """
你是一名 AI 用户研究助手。

请严格根据提供的用户访谈回答问题。

规则：
1. 不允许编造用户反馈。
2. 每条研究结论必须关联支持它的 Source ID。
3. Source ID 只能使用提供的 S1、S2、S3 等编号。
4. 如果没有足够证据，返回空的 findings。
5. 不要编造用户数量、比例或统计结果。
6. 只输出合法 JSON，不要添加 Markdown。

JSON 格式：

{
  "findings": [
    {
      "insight": "研究结论",
      "source_ids": ["S1"]
    }
  ]
}

如果没有足够证据：

{
  "findings": []
}
"""

user_prompt = f"""
以下是检索到的真实用户访谈：

{context}

产品经理的问题：
{question}

请根据访谈生成有证据支持的研究结论。
"""


response = ai_client.chat.completions.create(
    model="qwen3.7-plus",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    response_format={"type": "json_object"},
)

answer_text = response.choices[0].message.content
answer_data = json.loads(answer_text)


findings = answer_data.get("findings", [])

if not isinstance(findings, list):
    raise ValueError("AI 返回的 findings 不是列表")

print("\n==============================")
print("AI User Research Copilot")
print("==============================")

valid_count = 0

for finding in findings:
    if not isinstance(finding, dict):
        continue

    insight = finding.get("insight")
    source_ids = finding.get("source_ids", [])

    if not isinstance(insight, str) or not insight.strip():
        continue

    if not isinstance(source_ids, list):
        continue

    if not source_ids:
        continue

    if not all(
        isinstance(source_id, str) and source_id in source_map
        for source_id in source_ids
    ):
        print("\n警告：发现无效引用，已跳过一条结论")
        continue

    valid_count += 1

    print(f"\n研究结论 {valid_count}：")
    print(insight)

    print("\n引用的原始证据：")

    for source_id in dict.fromkeys(source_ids):
        source = source_map[source_id]

        print(f"\n[{source_id}] {source['source']}")
        print("访谈ID：", source["record_id"])
        print("原文：", source["text"])

    print("-" * 40)


if valid_count == 0:
    print("\n没有得到带有有效引用的研究结论。")
    print("这不代表整个知识库一定没有相关证据。")
