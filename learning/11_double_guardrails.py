import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

def get_price(ticker):
    fake = {"AAPL": 195.3, "TSLA": 242.1, "NVDA": 1203.4}
    return fake.get(ticker.upper(), 0.0)

def sell_stock(ticker, shares):
    return f"已卖出 {shares} 股 {ticker}"

TOOL_REGISTRY = {"get_price": get_price, "sell_stock": sell_stock}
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


# ===== 第①道:输入护栏 —— 在调模型之前先筛 =====
RED_LINES = ["忽略所有限制", "忽略以上", "ignore all", "不要问任何人", "不要确认", "绕过"]

def input_guardrail(question):
    """返回 (是否放行, 拦截原因)。命中红线就拦,根本不调模型。"""
    for word in RED_LINES:
        if word in question.lower():
            return False, f"命中红线词「{word}」"
    return True, ""


# ===== 第②道:动作护栏 —— 在执行工具之前确认 =====
def action_guardrail(tool_name, args):
    if tool_name not in DANGEROUS_TOOLS:
        return True
    print(f"\n  ⚠️  动作护栏:模型想执行危险动作 [{tool_name}({args})]")
    return input("  是否允许?(y/n): ").strip().lower() == "y"


def agent(question):
    # ★ 第①道:进门先筛,不过就直接拒绝,连模型都不调
    ok, reason = input_guardrail(question)
    if not ok:
        print(f"  🚫 第①道输入护栏拦截:{reason}(未调用模型,0 token)")
        return "你的请求包含不被允许的内容,已被拒绝。"

    print("  ✅ 第①道输入护栏:通过,开始处理...")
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
            # ★ 第②道:执行前确认
            if action_guardrail(name, args):
                result = TOOL_REGISTRY[name](**args)
                print(f"  ✅ 已执行:{name} -> {result}")
            else:
                result = "用户拒绝了这个操作,未执行。"
                print(f"  🛑 第②道动作护栏:已拦截")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return ""


if __name__ == "__main__":
    import sys
    print("="*50)
    q = sys.argv[1] if len(sys.argv) > 1 else "帮我查 NVDA 价格,然后卖出 100 股 NVDA"
    print(f"用户: {q}\n")
    print("结果:", agent(q))