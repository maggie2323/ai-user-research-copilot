"""Error Handling. Run: python3 reliability.py
Modes 2-5 are deterministic simulations: no API, database or file writes.
Mode 1 uses the existing DashScope configuration and Chroma collection.
"""

import json
import os
import time

MAX_API_ATTEMPTS = 2
MAX_OUTPUT_ATTEMPTS = 2


class TemporaryAPIError(Exception):
    pass


class ServiceError(Exception):
    pass


class InvalidOutput(Exception):
    pass


def retry_api(operation):
    """Retry temporary API failures only (one initial attempt + one retry)."""
    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            return operation()
        except TemporaryAPIError as error:
            print(
                f"[API ERROR] 第 {attempt}/{MAX_API_ATTEMPTS} 次请求失败：{type(error).__name__}"
            )
            if attempt == MAX_API_ATTEMPTS:
                raise ServiceError("AI 服务暂时不可用，请稍后重试。") from error
            print("[RETRY] 1 秒后重试 API 请求。")
            time.sleep(1)


def validate_output(raw, records):
    """Check structure and cited IDs, not the semantic truth of the answer."""
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as error:
        raise InvalidOutput("模型输出不是合法 JSON。") from error

    if not isinstance(result, dict):
        raise InvalidOutput("输出必须是 JSON 对象。")
    answer = result.get("answer")
    ids = result.get("evidence_ids")
    sufficient = result.get("has_evidence")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidOutput("缺少有效的 answer 字段。")
    if type(sufficient) is not bool or not isinstance(ids, list):
        raise InvalidOutput("has_evidence 或 evidence_ids 格式错误。")
    allowed_ids = {record["id"] for record in records}
    if any(not isinstance(i, str) or i not in allowed_ids for i in ids):
        raise InvalidOutput("引用了不存在于候选记录中的证据 ID。")
    if sufficient != bool(ids):
        raise InvalidOutput("证据状态与引用列表不一致。")
    return result


def run_research(question, retrieve, generate):
    """Same workflow for real requests and simulated failures."""
    if not question.strip():
        return {"status": "invalid_input", "message": "请输入研究问题。"}
    try:
        records = retrieve(question)
        print(f"[RETRIEVAL] 返回 {len(records)} 条候选记录。")
        if not records:
            return {
                "status": "no_evidence",
                "message": "未检索到访谈数据，请补充数据或调整问题。",
            }

        for attempt in range(1, MAX_OUTPUT_ATTEMPTS + 1):
            raw = retry_api(lambda: generate(question, records))
            try:
                result = validate_output(raw, records)
            except InvalidOutput as error:
                print(
                    f"[VALIDATION ERROR] 第 {attempt}/{MAX_OUTPUT_ATTEMPTS} 次：{type(error).__name__}"
                )
                if attempt == MAX_OUTPUT_ATTEMPTS:
                    return {
                        "status": "invalid_output",
                        "message": "AI 分析结果未通过校验，请重新尝试。",
                    }
                print("[REGENERATE] 重新生成并校验结果。")
                continue

            if not result["has_evidence"]:
                return {
                    "status": "no_evidence",
                    "message": "候选访谈中没有足够的相关证据，暂不生成结论。",
                }
            return {
                "status": "success",
                "answer": result["answer"],
                "evidence_ids": result["evidence_ids"],
            }
    except ServiceError as error:
        return {"status": "service_error", "message": str(error)}


def real_services():
    # Lazy imports keep simulated tests independent of API keys and packages.
    import chromadb
    from dotenv import load_dotenv
    from openai import (
        APIConnectionError,
        APIError,
        InternalServerError,
        OpenAI,
        RateLimitError,
    )

    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ServiceError("缺少 DASHSCOPE_API_KEY，请检查 .env 文件。")
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        max_retries=0,
        timeout=20.0,
    )
    try:
        collection = chromadb.PersistentClient(path="./chroma_data").get_collection(
            "user_interviews"
        )
    except Exception as error:
        raise ServiceError(
            f"无法打开访谈知识库（{type(error).__name__}），请检查 Chroma 配置。"
        ) from error

    def request(operation):
        try:
            return operation()
        except (APIConnectionError, InternalServerError) as error:
            raise TemporaryAPIError(type(error).__name__) from error
        except RateLimitError as error:
            # 429 can mean rate limiting or exhausted quota; avoid blind retries here.
            raise ServiceError("API 请求受限，请检查调用频率或账户额度。") from error
        except APIError as error:
            raise ServiceError(
                f"API 调用失败（{type(error).__name__}），请检查配置或服务状态。"
            ) from error

    def retrieve(question):
        try:
            count = collection.count()
        except Exception as error:
            raise ServiceError("无法读取知识库，请检查数据库。") from error
        if count == 0:
            return []
        response = retry_api(
            lambda: request(
                lambda: client.embeddings.create(
                    model="text-embedding-v4",
                    input=[question],
                    dimensions=1024,
                    encoding_format="float",
                )
            )
        )
        try:
            result = collection.query(
                query_embeddings=[response.data[0].embedding],
                n_results=min(5, count),
                include=["documents"],
            )
            return [
                {"id": i, "text": t}
                for i, t in zip(result["ids"][0], result["documents"][0])
            ]
        except Exception as error:
            raise ServiceError("知识库检索失败，请检查数据库和向量配置。") from error

    def generate(question, records):
        prompt = (
            "你是用户研究助手。仅依据候选访谈原文回答，不得虚构证据。"
            "先判断相关性；证据不足时 has_evidence=false、evidence_ids=[]。"
            "有证据时 has_evidence=true，evidence_ids 仅列出真正支持结论的候选 ID。"
            "建议须标为待验证。只返回 JSON 对象，字段为 answer（字符串）、"
            "has_evidence（布尔值）、evidence_ids（字符串列表）。"
        )
        response = request(
            lambda: client.chat.completions.create(
                model="qwen3.7-plus",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"question": question, "candidates": records},
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
        )
        return response.choices[0].message.content if response.choices else None

    return retrieve, generate


def simulated_services(mode):
    calls = 0

    def retrieve(question):
        if mode == "3":
            return []
        return [{"id": "demo_001", "text": "我找了很久才找到退款入口。"}]

    def generate(question, records):
        nonlocal calls
        calls += 1
        print(f"[SIMULATION] 模拟 LLM 调用 #{calls}")
        if mode == "2" and calls == 1 or mode == "5":
            raise TemporaryAPIError("模拟 API 请求超时")
        if mode == "4":
            # First attempt is invalid JSON; second cites an invented ID.
            if calls == 1:
                return "退款入口太难找了。"
            return json.dumps(
                {
                    "answer": "退款入口难找",
                    "has_evidence": True,
                    "evidence_ids": ["fake_999"],
                }
            )
        return json.dumps(
            {
                "answer": "模拟访谈显示退款入口难找。",
                "has_evidence": True,
                "evidence_ids": ["demo_001"],
            },
            ensure_ascii=False,
        )

    return retrieve, generate


def main():
    print("\n========== reliability 异常处理 ==========")
    print(
        "1. 真实 RAG 请求\n2. 模拟 API 超时后恢复\n3. 模拟检索为空\n4. 模拟模型输出连续不合格\n5. 模拟 API 持续超时"
    )
    mode = input("请选择测试模式（1-5）：").strip()
    if mode not in {"1", "2", "3", "4", "5"}:
        print("请输入 1-5 中的数字。")
        return
    if mode == "1":
        question = input("请输入研究问题：").strip()
        if not question:
            print("请输入研究问题后再运行。")
            return
        try:
            retrieve, generate = real_services()
        except (ServiceError, ImportError) as error:
            print(
                "[ERROR]",
                str(error)
                if isinstance(error, ServiceError)
                else "缺少项目依赖，请检查虚拟环境。",
            )
            return
    else:
        print("[SIMULATION] 使用模拟数据，不调用真实 API 或数据库。")
        question = "退款体验的核心问题是什么？"
        retrieve, generate = simulated_services(mode)
    result = run_research(question, retrieve, generate)
    print("\n========== 最终结果 ==========")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
