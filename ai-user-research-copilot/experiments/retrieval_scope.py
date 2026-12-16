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


response = ai_client.embeddings.create(
    model="text-embedding-v4",
    input=[question],
    dimensions=1024,
    encoding_format="float",
)

query_vector = response.data[0].embedding


results = collection.query(
    query_embeddings=[query_vector],
    n_results=collection.count(),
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
            "source": metadata.get("source", "Unknown"),
            "distance": distance,
        }
    )


print("\n========== 所有检索结果 ==========")

for index, record in enumerate(records, start=1):
    print(f"\nRank {index}")
    print("ID:", record["id"])
    print("Distance:", round(record["distance"], 4))
    print("原文:", record["text"])


print("\n选择检索策略：")
print("1 = Top-K（固定前三条）")
print("2 = Distance Threshold（距离阈值）")

mode = input("请输入 1 或 2（默认 1）：").strip()

if mode == "2":
    threshold = float(input("请输入最大允许 Distance："))

    if threshold < 0:
        raise ValueError("Distance 阈值不能为负数")

    selected = [record for record in records if record["distance"] <= threshold]

else:
    selected = records[:3]


print("\n========== 最终选择的证据 ==========")

for record in selected:
    print(record["id"], "| Distance:", round(record["distance"], 4))

if not selected:
    raise SystemExit("\n没有符合条件的证据，本次不调用 Qwen。")

print("\n========== RETRIEVAL SUMMARY ==========")

print("数据库记录总数：", collection.count())
print("检索候选数量：", len(records))
print("最终保留数量：", len(selected))
print("被过滤数量：", len(records) - len(selected))

print("当前检索策略：", "Threshold" if mode == "2" else "Top-K")

if mode == "2":
    print("Distance Threshold：", threshold)


source_map = {record["id"]: record for record in selected}

context_parts = []

for record in selected:
    context_parts.append(f"访谈ID：{record['id']}\n原始反馈：{record['text']}")

context = "\n\n".join(context_parts)


system_prompt = """
你是一名 AI 用户研究助手。

只能根据提供的用户访谈回答问题。

规则：
1. 只总结与问题直接相关的证据。
2. 不允许编造访谈内容、人数或百分比。
3. 每条结论必须有支持它的访谈ID。
4. 只能引用提供的访谈ID。
5. 如果没有相关证据，返回空的 findings。
6. 只输出合法 JSON。

JSON 格式：
{
  "findings": [
    {
      "insight": "研究结论",
      "source_ids": ["interview_001"]
    }
  ]
}
"""

user_prompt = f"""
以下是检索到的用户访谈：

{context}

用户研究问题：
{question}

请生成有证据支持的研究结论。
"""

answer_response = ai_client.chat.completions.create(
    model="qwen3.7-plus",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    response_format={"type": "json_object"},
)

answer_text = answer_response.choices[0].message.content
answer_data = json.loads(answer_text)


print("\n========== Qwen 原始 JSON ==========")
print(json.dumps(answer_data, ensure_ascii=False, indent=2))

print("\n========== 验证后的研究结论 ==========")

findings = answer_data.get("findings", [])

if not isinstance(findings, list):
    raise ValueError("findings 必须是列表")

valid_count = 0

for finding in findings:
    if not isinstance(finding, dict):
        continue

    insight = finding.get("insight")
    source_ids = finding.get("source_ids", [])

    if not isinstance(insight, str) or not insight.strip():
        continue

    if not isinstance(source_ids, list) or not source_ids:
        continue

    if not all(
        isinstance(source_id, str) and source_id in source_map
        for source_id in source_ids
    ):
        print("\n警告：发现不存在的引用ID")
        continue

    valid_count += 1

    print(f"\n结论 {valid_count}：{insight}")

    for source_id in dict.fromkeys(source_ids):
        print(f"\n证据：{source_id}")
        print(source_map[source_id]["text"])

if valid_count == 0:
    print("\n没有得到带有有效引用的研究结论。")

print("\n请人工检查：")
print("1. 检索结果是否相关？")
print("2. 有没有遗漏重要访谈？")
print("3. 结论是否得到原文支持？")
print("4. 引用ID是否与结论匹配？")
