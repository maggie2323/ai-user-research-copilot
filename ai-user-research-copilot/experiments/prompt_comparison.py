import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

if not api_key:
    raise ValueError("没有找到 DASHSCOPE_API_KEY，请检查 .env 文件")

client = OpenAI(
    api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)


feedback = """
我找了半天才找到退款入口，
进去之后也不知道钱什么时候能退回来，
真的很烦。
"""

# PROMPT V1
# 模糊版本


prompt_v1 = f"""
分析下面的用户反馈。

请返回 JSON，包括：
pain_point
category
severity
evidence

用户反馈：
{feedback}
"""

# PROMPT V2
# 增加明确规则


prompt_v2 = f"""
分析下面的用户反馈。

你的任务是识别用户最核心的产品痛点。

请返回 JSON，包括：

pain_point：
一句话描述最核心的问题。

category：
只能从下面选择一个：
Navigation
Performance
Information
Functionality
Usability
Other

severity：
只能是 Low、Medium、High。

evidence：
直接引用能够支持判断的用户原话。

要求：

1. 不要编造用户没有提供的信息。
2. 如果反馈包含多个问题，只选择对用户任务影响最大的一个作为核心痛点。
3. evidence 必须来自用户原话。

用户反馈：
{feedback}
"""

# PROMPT V3


prompt_v3 = f"""
你正在为一个电商产品分析用户反馈。

目标：
识别最值得产品团队优先处理的核心用户痛点。

请返回 JSON，包括：

pain_point
category
severity
evidence


CATEGORY 规则：

Navigation
= 用户难以找到入口、页面或功能。

Performance
= 加载速度、响应速度或系统性能问题。

Information
= 状态、流程、时间或信息表达不清楚。

Functionality
= 功能无法使用、失败或缺失。

Usability
= 功能可以使用，但操作困难或体验复杂。

Other
= 无法归入以上类别。


SEVERITY 规则：

High
= 用户无法完成核心任务，或问题导致任务失败。

Medium
= 用户仍然可以完成任务，但存在明显阻碍、额外操作或重要信息缺失。

Low
= 轻微体验问题，不明显影响任务完成。


分析规则：

1. 只根据用户提供的信息判断。
2. 不要推测用户没有表达的事实。
3. 如果存在多个痛点，选择对核心任务影响最大的一个。
4. evidence 必须直接引用用户原话。
5. category 和 severity 必须严格按照以上规则判断。

用户反馈：

{feedback}
"""

# SYSTEM PROMPT


system_prompt = """
你是一名专业、严谨的用户研究分析师。

你的任务是根据产品团队制定的规则分析用户反馈。

不要添加用户没有提供的信息。
请严格按照 JSON 格式输出。
"""


def run_prompt(prompt):

    response = client.chat.completions.create(
        model="qwen3.7-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)

    return result


result_v1 = run_prompt(prompt_v1)
result_v2 = run_prompt(prompt_v2)
result_v3 = run_prompt(prompt_v3)


print("\n========== PROMPT V1 ==========")
print(json.dumps(result_v1, ensure_ascii=False, indent=2))

print("\n========== PROMPT V2 ==========")
print(json.dumps(result_v2, ensure_ascii=False, indent=2))

print("\n========== PROMPT V3 ==========")
print(json.dumps(result_v3, ensure_ascii=False, indent=2))
