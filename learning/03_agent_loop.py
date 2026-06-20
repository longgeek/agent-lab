import os, json
from random import choices
from dotenv import load_dotenv
from openai import OpenAI

from step2 import tools

load_dotenv()
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

def get_price(ticker):
    fake = {"AAPL": 195.3, "TSLA": 242.1, "NVDA": 1203.4}
    return fake.get(ticker.upper(), 0.0)

# 按名字找到真函数的小表：模型说要调哪个，就从这儿取
TOOL_REGISTRY = {"get_price": get_price}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "查询某只股票的当前价格",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "股票代码,如 AAPL"}
                },
            },
        },
    }
]

def run_agent(user_input, max_turns=6):
    messages = [
        {"role": "system", "content": "你是助手，可以调用工具。完成任务后直接回答用户"},
        {"role": "user", "content": user_input},
    ]
    for turn in range(max_turns):
        resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content

        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            fn = TOOL_REGISTRY[call.function.name]
            result = fn(**args)
            print(f" [第{turn+1}轮] 调用: {call.function.name}({args}) => {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result)
            })
    return "(到达最大轮数，强制停止)"

print(run_agent("AAPL 和 NVDA 谁更贵?贵多少？"))