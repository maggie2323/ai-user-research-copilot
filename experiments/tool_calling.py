"""AI User Research Copilot: Tool Calling

Run from the existing project directory:
    python experiments/tool_calling.py

Requires the user_interviews collection.
"""

import json
import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("找不到 DASHSCOPE_API_KEY，请检查项目中的 .env 文件。")

ai_client = OpenAI(
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
db_client = chromadb.PersistentClient(path="./chroma_data")
collection = db_client.get_or_create_collection(name="user_interviews")
if collection.count() == 0:
    raise ValueError(
        "知识库为空。请先运行 experiments/seed_interviews.py，或通过 app_v1.py 录入反馈。"
    )


def search_interviews(query, top_k=5):
    """Semantic search of existing user interviews in Chroma."""
    top_k = max(1, min(int(top_k), 10, collection.count()))
    embedding_response = ai_client.embeddings.create(
        model="text-embedding-v4",
        input=[query],
        dimensions=1024,
        encoding_format="float",
    )
    query_vector = embedding_response.data[0].embedding
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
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
    return {"results": records}


def get_interview_by_id(interview_id):
    """Look up a specific interview by its stable Chroma ID."""
    result = collection.get(
        ids=[interview_id],
        include=["documents", "metadatas"],
    )
    if not result["ids"]:
        return {"found": False, "message": f"找不到访谈 {interview_id}"}
    return {
        "found": True,
        "id": result["ids"][0],
        "text": result["documents"][0],
        "source": (result["metadatas"][0] or {}).get("source", "Unknown"),
    }


tools = [
    {
        "type": "function",
        "function": {
            "name": "search_interviews",
            "description": "按用户研究问题在 Chroma 中语义搜索访谈。适合查找退款、登录、性能等用户痛点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要搜索的用户研究问题"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回多少条候选访谈，默认 5，最大 10",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_interview_by_id",
            "description": "通过准确的访谈 ID（例如 interview_004）查询访谈原文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "interview_id": {
                        "type": "string",
                        "description": "要查询的完整访谈 ID，例如 interview_004",
                    }
                },
                "required": ["interview_id"],
            },
        },
    },
]


def execute_tool(name, arguments):
    if not isinstance(arguments, dict):
        return {"error": "工具参数必须是 JSON 对象"}
    try:
        if name == "search_interviews":
            return search_interviews(
                query=arguments["query"],
                top_k=arguments.get("top_k", 5),
            )
        if name == "get_interview_by_id":
            return get_interview_by_id(interview_id=arguments["interview_id"])
        return {"error": f"不允许调用未知工具：{name}"}
    except (KeyError, ValueError, TypeError) as exc:
        return {"error": f"工具参数错误：{exc}"}


question = input("\n请输入你的问题：").strip()
if not question:
    raise ValueError("问题不能为空")

messages = [
    {
        "role": "system",
        "content": (
            "你是 AI User Research Copilot。"
            "如果用户询问访谈内容、反馈或研究结论，必须先调用合适的工具获取真实数据。"
            "若用户明确提供访谈 ID，优先使用 get_interview_by_id；"
            "若用户询问某类痛点，优先使用 search_interviews。"
            "只能根据工具实际返回的访谈内容陈述研究事实，并在结论后标注访谈 ID。"
            "不要编造访谈、统计比例或不存在的引用。"
            "若检索结果不足以支持某项结论，明确说明证据不足。"
            "检索结果可能包含无关资料，回答前应检查相关性。"
        ),
    },
    {"role": "user", "content": question},
]

first_response = ai_client.chat.completions.create(
    model="qwen3.7-plus",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
assistant_message = first_response.choices[0].message

if not assistant_message.tool_calls:
    print("\nQwen 没有请求工具调用。")
    print("\n========== Qwen 回答 ==========")
    print(assistant_message.content or "（模型未返回文本）")
else:
    # Preserve the tool-call message so the tool results can be matched by ID.
    messages.append(assistant_message.model_dump(exclude_none=True))

    for tool_call in assistant_message.tool_calls:
        tool_name = tool_call.function.name
        raw_arguments = tool_call.function.arguments or "{}"
        print("\n========== TOOL CALL ==========")
        print("Qwen 选择的工具：", tool_name)
        print("Qwen 提供的参数：", raw_arguments)

        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            tool_result = {"error": "模型提供的工具参数不是合法 JSON"}
        else:
            tool_result = execute_tool(tool_name, arguments)

        print("Python 执行结果：")
        print(json.dumps(tool_result, ensure_ascii=False, indent=2))

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            }
        )

    # This is ONE tool-calling round, not an autonomous multi-step agent.
    final_response = ai_client.chat.completions.create(
        model="qwen3.7-plus",
        messages=messages,
    )
    print("\n========== Qwen 最终回答 ==========")
    print(final_response.choices[0].message.content or "（模型未返回文本）")
