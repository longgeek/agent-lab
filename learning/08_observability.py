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

# 观测器：专门负责记录每一步，和 agent 逻辑分开 
class Tracer:
    def __init__(self):
        # 把每一步的记录在这里
        self.events = []

    def log(self, step_type, detail, tokens=0, seconds=0.0):
        self.events.append({
            "step": step_type,
            "detail": detail,
            "tokens": tokens,
            "seconds": round(seconds, 2),
        })

    def report(self):
        # 跑完，把记录汇总打印成一份调用链报告
        print("\n=== 调用链报告 ===\n")
        total_tokens, total_time = 0, 0.0
        for i, e in enumerate(self.events, 1):
            print(f"[{i}] {e['step']}: {e['detail']}  (tokens={e['tokens']}, {e['seconds']}s)")
            total_tokens += e["tokens"]
            total_time += e["seconds"]
        print(f"----- 合计: {total_tokens} tokens, {round(total_time,2)}s -----")
     
def agent(question, tracer):
    tracer.log("用户提问", question)
    messages = [
        {"role": "system", "content": "你是助手,可以调用工具查股价。"},
        {"role": "user", "content": question},
    ]
    for turn in range(5):
        t0 = time.time()                                   # 计时开始
        resp = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
        dt = time.time() - t0                              # 这次模型调用花了多久
        msg = resp.choices[0].message
        messages.append(msg)
        used = resp.usage.total_tokens                     # 这次烧了多少 token

        if not msg.tool_calls:
            tracer.log(f"第{turn+1}轮·模型给答案", msg.content[:40], used, dt)
            return msg.content

        # 记录:这一轮模型决定调哪些工具
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            tracer.log(f"第{turn+1}轮·模型要调工具", f"{call.function.name}({args})", used, dt)
            result = TOOL_REGISTRY[call.function.name](**args)
            tracer.log(f"第{turn+1}轮·工具返回", f"{call.function.name} -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return ""


if __name__ == "__main__":
    tracer = Tracer()
    answer = agent("AAPL 和 NVDA 哪个更贵?", tracer)
    print("最终答案:", answer)
    tracer.report()        # ← 打印完整调用链