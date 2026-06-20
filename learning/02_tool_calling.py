import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

# ① 真正的工具:一个普通函数(先用假数据,不接真行情)
def get_price(ticker):
    fake = {"AAPL": 195.3, "TSLA": 242.1, "NVDA": 1203.4}
    return fake.get(ticker.upper(), 0.0)

# ② 工具"说明书":告诉模型有这么个工具、怎么用(模型只看这段)
tools = [{
    "type": "function",
    "function": {
        "name": "get_price",
        "description": "查询某只股票的当前价格",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "股票代码,如 AAPL"}
            },
            "required": ["ticker"],
        },
    },
}]

# ③ 纸条:一个需要工具才能答的问题
messages = [{"role": "user", "content": "你好呀"}]

# ④ 第一次递纸条:模型看了说明书,自己决定要不要用工具
resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
msg = resp.choices[0].message

if msg.tool_calls:                                  # 模型说"我要调工具"
    messages.append(msg)                            # 把模型这个决定记进纸条
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)  # 模型给的参数(是 JSON 字符串)
        print(f"→ 模型决定调用: {call.function.name}({args})")
        result = get_price(**args)                  # ⑤ 你的代码真去执行
        messages.append({                           # ⑥ 把结果写回纸条
            "role": "tool",
            "tool_call_id": call.id,
            "content": str(result),
        })
    # ⑦ 第二次递纸条:这次带着工具结果,模型接出人话
    resp2 = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
    print("最终回答:", resp2.choices[0].message.content)
else:
    print("模型没调工具,直接答:", msg.content)