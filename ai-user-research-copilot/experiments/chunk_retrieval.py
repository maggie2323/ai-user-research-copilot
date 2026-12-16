import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ai_client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

db_client = chromadb.PersistentClient(path="./chroma_data")


interviews = [
    {
        "id": "user_001",
        "source": "Interview 01",
        "text": (
            "退款入口藏得很深，我找了很久。"
            "提交退款后，页面没有显示处理进度。"
            "我不知道钱什么时候回到银行卡。"
        ),
    },
    {
        "id": "user_002",
        "source": "Interview 02",
        "text": (
            "登录时经常收不到验证码。"
            "重新发送按钮有时没有反应。"
            "我需要等待很久才能进入账户。"
        ),
    },
    {
        "id": "user_003",
        "source": "Interview 03",
        "text": (
            "订单页面打开非常慢。筛选按钮藏在页面最下面。我很难找到以前购买的商品。"
        ),
    },
]


def split_into_chunks(text, chunk_size):

    sentences = [sentence.strip() for sentence in text.split("。") if sentence.strip()]

    chunks = []

    for i in range(0, len(sentences), chunk_size):
        selected = sentences[i : i + chunk_size]

        chunk = "。".join(selected) + "。"

        chunks.append(chunk)

    return chunks


def build_collection(name, chunk_size):

    collection = db_client.get_or_create_collection(name=name)

    records = []

    for interview in interviews:
        chunks = split_into_chunks(interview["text"], chunk_size)

        for index, chunk in enumerate(chunks):
            records.append(
                {
                    "id": f"{interview['id']}_chunk_{index}",
                    "text": chunk,
                    "source": interview["source"],
                }
            )

    existing = collection.get(ids=[item["id"] for item in records])

    existing_ids = set(existing["ids"])

    new_records = [item for item in records if item["id"] not in existing_ids]

    if new_records:
        texts = [item["text"] for item in new_records]

        response = ai_client.embeddings.create(
            model="text-embedding-v4",
            input=texts,
            dimensions=1024,
            encoding_format="float",
        )

        ordered_data = sorted(response.data, key=lambda item: item.index)

        vectors = [item.embedding for item in ordered_data]

        collection.add(
            ids=[item["id"] for item in new_records],
            documents=texts,
            embeddings=vectors,
            metadatas=[{"source": item["source"]} for item in new_records],
        )

    print(name, "总 Chunk 数量：", collection.count())

    return collection


small_collection = build_collection(name="chunk_retrieval_small_chunks", chunk_size=1)

large_collection = build_collection(name="chunk_retrieval_large_chunks", chunk_size=2)


question = input("\n请输入搜索问题（直接回车使用默认问题）：").strip()

if not question:
    question = "退款后什么时候到账，在哪里看处理进度？"


response = ai_client.embeddings.create(
    model="text-embedding-v4",
    input=[question],
    dimensions=1024,
    encoding_format="float",
)

query_vector = response.data[0].embedding


for name, collection in [
    ("Small Chunks", small_collection),
    ("Large Chunks", large_collection),
]:
    for top_k in [1, 3, 5]:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        print("\n========================")
        print(name, "| Top-K =", top_k)
        print("========================")

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for i, (document, metadata, distance) in enumerate(
            zip(documents, metadatas, distances), start=1
        ):
            print(f"\nResult {i}")
            print("内容：", document)
            print("来源：", metadata["source"])
            print("Distance：", round(distance, 4))
