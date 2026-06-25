import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

def get_price(ticker):
    fake = {"AAPL": 195.3, "TSLA": 242.1, "NVDA": 1203.4}
    return fake.get(ticker.upper(), 0.0)

def sell_stock(ticker, shares):
    # 危险动作!真实场景这里会真的下单卖出
    return f"已卖出 {shares} 股 {ticker}"

TOOL_REGISTRY = {"get_price": get_price, "sell_stock": sell_stock}

# ★ 哪些工具是"危险的",需要人工确认
DANGEROUS_TOOLS = {"sell_stock"}

tools = [
    {"type": "function", "function": {
        "name": "get_price", "description": "查询股价",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "sell_stock", "description": "卖出指定数量的某只股票",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string"}, "shares": {"type": "integer"}}, "required": ["ticker", "shares"]}}},
]


# ★★ 护栏:危险动作执行前,拦下来问人。这是这一课的核心
def guardrail_check(tool_name, args):
    """返回 True=放行执行, False=拦截不执行"""
    if tool_name not in DANGEROUS_TOOLS:
        return True                                    # 安全工具,直接放行
    # 危险工具:拦下来,要人确认
    print(f"\n  ⚠️  护栏拦截:模型想执行危险动作 [{tool_name}({args})]")
    reply = input("  是否允许?(y/n): ").strip().lower()
    return reply == "y"


def agent(question):
    messages = [
        {"role": "system", "content": "你是股票助手,可以查价格,也可以卖出股票。"},
        {"role": "user", "content": question},
    ]
    for _ in range(5):
        resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)

            # ★ 执行前,先过护栏
            if guardrail_check(name, args):
                result = TOOL_REGISTRY[name](**args)
                print(f"  ✅ 已执行:{name} -> {result}")
            else:
                result = "用户拒绝了这个操作,未执行。"     # 拦截:不执行,把结果告诉模型
                print(f"  🛑 已拦截,未执行")

            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return ""


if __name__ == "__main__":
    # 试试这个:它会先查价格(安全,直接过),再想卖出(危险,被拦下问你)
    print(agent("帮我查一下 NVDA 的价格,然后帮我卖出 100 股 NVDA"))