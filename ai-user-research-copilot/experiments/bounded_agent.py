"""AI User Research Copilot: A bounded Agent loop

Run this file from the existing project directory:
    python experiments/bounded_agent.py

Reuses:
- DASHSCOPE_API_KEY in .env
- Qwen via the Alibaba Bailian OpenAI-compatible endpoint
- The existing Chroma collection: user_interviews

tool_calling had one tool-calling round.
bounded_agent lets Qwen inspect tool results and decide whether to call another tool.
Python still executes only the tools explicitly allowed below.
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
    """Search user interviews semantically in Chroma."""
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
    """Retrieve one interview by its exact Chroma ID."""
    result = collection.get(
        ids=[interview_id],
        include=["documents", "metadatas"],
    )

    if not result["ids"]:
        return {
            "found": False,
            "message": f"找不到访谈 {interview_id}",
        }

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
            "description": (
                "按研究主题在用户访谈中进行语义搜索。"
                "适合查找退款、登录、订单、性能等用户问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "具体、清晰的检索主题或问题",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回候选访谈数量，默认 5，最大 10",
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
            "description": "通过准确的访谈 ID 获取原文，例如 interview_004。",
            "parameters": {
                "type": "object",
                "properties": {
                    "interview_id": {
                        "type": "string",
                        "description": "完整访谈 ID，例如 interview_004",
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


system_prompt = """
你是 AI User Research Copilot，一个基于真实用户访谈进行分析的 Agent。

你的目标是：根据用户的问题，主动获取足够的访谈证据，再给出有依据的研究结论。

你可以使用以下工具：
1. search_interviews：按主题语义搜索访谈。
2. get_interview_by_id：按准确 ID 获取访谈原文。

工作规则：
- 先理解用户问题需要回答哪些部分。
- 如果问题涉及多个主题，检查每个主题是否都有证据；缺少某个主题时，可以针对该主题继续搜索。
- 收到工具结果后，先判断结果是否与问题相关、是否足以支持结论。
- 如果证据不足，可以换一个更具体的检索表达继续搜索。
- 不要重复完全相同的搜索；没有新证据时应停止。
- 证据已经足够时，停止调用工具并回答。
- 只能根据工具实际返回的访谈内容陈述研究事实。
- 结论后标注对应访谈 ID。
- 不要编造访谈、统计比例或不存在的引用。
- 如果现有资料无法回答，明确说明证据不足。

你需要自己决定下一步调用哪个工具，或者是否已经可以回答。
"""

question = input("\n请输入你的研究问题：").strip()
if not question:
    raise ValueError("问题不能为空。")

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": question},
]

MAX_DECISION_ROUNDS = 5
MAX_TOOL_CALLS = 5

tool_call_count = 0
finished = False

for round_number in range(1, MAX_DECISION_ROUNDS + 1):
    print(f"\n========== AGENT 决策轮次 {round_number} ==========")

    response = ai_client.chat.completions.create(
        model="qwen3.7-plus",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    assistant_message = response.choices[0].message

    if not assistant_message.tool_calls:
        print("\n========== Agent 最终回答 ==========")
        print(assistant_message.content or "（模型未返回文本）")
        finished = True
        break

    messages.append(assistant_message.model_dump(exclude_none=True))

    # Python executes each requested tool, subject to the call limit.
    for tool_call in assistant_message.tool_calls:
        tool_name = tool_call.function.name
        raw_arguments = tool_call.function.arguments or "{}"

        print("\n[Agent 决策] 请求调用工具：", tool_name)
        print("[Agent 决策] 工具参数：", raw_arguments)

        if tool_call_count >= MAX_TOOL_CALLS:
            tool_result = {
                "error": f"已达到本次运行的工具调用上限（{MAX_TOOL_CALLS} 次）。请根据已有证据回答。"
            }
            limit_reached = True
        else:
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                tool_result = {"error": "模型提供的工具参数不是合法 JSON"}
            else:
                tool_result = execute_tool(tool_name, arguments)

            tool_call_count += 1
            limit_reached = False

        print("[Python 执行结果]")
        print(json.dumps(tool_result, ensure_ascii=False, indent=2))

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            }
        )

    if limit_reached:
        break


# If the loop ends because of a safety limit, ask Qwen to conclude using
# only the evidence already collected. No more tools are offered in this call.
if not finished:
    print("\n[Agent] 已停止继续调用工具，正在根据现有证据整理回答……")

    final_response = ai_client.chat.completions.create(
        model="qwen3.7-plus",
        messages=messages
        + [
            {
                "role": "user",
                "content": (
                    "请停止调用工具。只根据目前对话中已经返回的访谈证据，"
                    "给出最终回答；如果证据不足，请明确说明。"
                ),
            }
        ],
    )

    print("\n========== Agent 最终回答 ==========")
    print(final_response.choices[0].message.content or "（模型未返回文本）")


print("\n========== Agent 运行摘要 ==========")
print("工具调用次数：", tool_call_count)
print("最大工具调用次数：", MAX_TOOL_CALLS)
print("最大决策轮数：", MAX_DECISION_ROUNDS)
