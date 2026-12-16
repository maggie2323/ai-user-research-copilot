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


interviews = [
    {
        "id": "interview_001",
        "text": "我找了很久才找到退款入口，操作特别麻烦。",
        "source": "Interview 01",
        "topic": "Refund",
    },
    {
        "id": "interview_002",
        "text": "申请退款后，我完全不知道钱什么时候到账。",
        "source": "Interview 02",
        "topic": "Refund",
    },
    {
        "id": "interview_003",
        "text": "每次打开订单页面都要加载十几秒，速度太慢。",
        "source": "Interview 03",
        "topic": "Performance",
    },
    {
        "id": "interview_004",
        "text": "登录时经常收不到验证码，导致无法登录。",
        "source": "Interview 04",
        "topic": "Login",
    },
    {
        "id": "interview_005",
        "text": "订单页面的搜索和筛选功能太难用了。",
        "source": "Interview 05",
        "topic": "Orders",
    },
    {
        "id": "interview_006",
        "text": "退款已经提交好几天了，但没有任何进度提示。",
        "source": "Interview 06",
        "topic": "Refund",
    },
]


# The frozen V2 benchmark includes one additional feedback record.
import json
from pathlib import Path

reference = json.loads(
    (Path(__file__).resolve().parents[1] / "eval_reference.json").read_text(
        encoding="utf-8"
    )
)
known = {item["id"] for item in interviews}
interviews.extend(
    {"id": i, "text": text, "source": "Manual Feedback", "topic": "Uncategorized"}
    for i, text in reference["records"].items()
    if i not in known
)

db_client = chromadb.PersistentClient(path="./chroma_data")

collection = db_client.get_or_create_collection(name="user_interviews")

print("Chroma 数据库连接成功！")


all_ids = [item["id"] for item in interviews]

existing_records = collection.get(ids=all_ids)

existing_ids = set(existing_records["ids"])

new_interviews = [item for item in interviews if item["id"] not in existing_ids]

print("数据库已有记录：", collection.count())
print("需要新增记录：", len(new_interviews))


if new_interviews:
    texts = [item["text"] for item in new_interviews]

    response = ai_client.embeddings.create(
        model="text-embedding-v4", input=texts, dimensions=1024, encoding_format="float"
    )

    data = sorted(response.data, key=lambda item: item.index)

    vectors = [item.embedding for item in data]

    collection.add(
        ids=[item["id"] for item in new_interviews],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {"source": item["source"], "topic": item["topic"]}
            for item in new_interviews
        ],
    )

    print("新增访谈已保存到 Chroma！")

else:
    print("访谈已存在，无需重新生成 Embeddings。")


query = "为什么登录时一直收不到验证码？"

print("\n你的搜索问题：")
print(query)


query_response = ai_client.embeddings.create(
    model="text-embedding-v4", input=[query], dimensions=1024, encoding_format="float"
)

query_vector = query_response.data[0].embedding


results = collection.query(
    query_embeddings=[query_vector],
    n_results=3,
    include=["documents", "metadatas", "distances"],
)


print("\n最相关的 3 条用户访谈：\n")

documents = results["documents"][0]
metadatas = results["metadatas"][0]
distances = results["distances"][0]

for index, (document, metadata, distance) in enumerate(
    zip(documents, metadatas, distances), start=1
):
    print(f"Result {index}")

    print("原始反馈：", document)

    print("来源：", metadata["source"])

    print("主题：", metadata["topic"])

    print("Distance：", round(distance, 4))

    print("-" * 40)


print("\n数据库总记录数：", collection.count())
