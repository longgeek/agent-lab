import os, json, time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

def get_price(ticker):
    fake = {"AAPL": 195.3, "TSLA": 242.1, "NVDA": 1203.4}
    return fake.get(ticker.upper(), 0.0)

TOOL_REGISTRY = {"get_price": get_price}
tools = [{
    "type": "function",
    "function": {
        "name": "get_price",
        "description": "查询某只股票的当前价格",
        "parameters": {"type": "object",
                       "properties": {"ticker": {"type": "string"}},
                       "required": ["ticker"]},
    },
}]

# ===== 缓存:就是一个"备忘录"字典,问题 -> 答案 =====
CACHE = {}

def agent_core(question):
    """真正调模型干活的部分(没缓存时走这里)"""
    messages = [
        {"role": "system", "content": "你是助手,可以调用工具查股价。"},
        {"role": "user", "content": question},
    ]
    for _ in range(5):
        resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = TOOL_REGISTRY[call.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return ""

def agent(question):
    """带缓存的入口:先查备忘录,有就直接返回,没有才真干活"""
    if question in CACHE:                          # ① 命中缓存
        print(f"  ⚡ 缓存命中,直接返回(0 token, 0 秒)")
        return CACHE[question]

    print(f"  🐢 缓存未命中,调用模型...")           # ② 没命中,真干活
    t0 = time.time()
    answer = agent_core(question)
    print(f"     耗时 {time.time()-t0:.2f} 秒")
    CACHE[question] = answer                       # ③ 把答案存进备忘录
    return answer


if __name__ == "__main__":
    q = "NVDA 现在多少钱?"

    print("第一次问:")
    print("  答案:", agent(q)[:40], "...\n")

    print("第二次问(同一个问题):")
    print("  答案:", agent(q)[:40], "...")