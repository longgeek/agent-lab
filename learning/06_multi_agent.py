import os, json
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


# ===== 执行者:就是你 S1 做的那个会调工具的单 agent,原样搬过来 =====
def worker(task):
    """接一个具体的小任务,会调工具、会循环,把它做完,返回结果文本"""
    messages = [
        {"role": "system", "content": "你是执行者,用工具完成交给你的这一步,简洁返回结果。"},
        {"role": "user", "content": task},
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
    return "(执行者未能完成)"


# ===== 规划者:不干活,只把大任务拆成一个步骤列表 =====
def planner(task):
    """把大任务拆成几步,返回一个步骤的列表(每步是一句话)"""
    messages = [
        {"role": "system", "content":
            "你是任务规划者。把用户任务拆成几个独立的小步骤,"
            "每步是一句可直接执行的指令。只输出步骤,每行一步,不要解释,不要编号。"},
        {"role": "user", "content": task},
    ]
    resp = client.chat.completions.create(model="deepseek-chat", messages=messages)
    steps = [line.strip() for line in resp.choices[0].message.content.splitlines() if line.strip()]
    return steps


# ===== 编排:规划者拆 → 执行者逐个做 → 汇总 =====
def run(task):
    print(f"【总任务】{task}\n")

    steps = planner(task)                          # ① 规划
    print("【规划者拆出的步骤】")
    for s in steps:
        print("  -", s)
    print()

    results = []
    for i, step in enumerate(steps, 1):            # ② 逐步交给执行者
        r = worker(step)
        print(f"【执行第{i}步】{step}\n  → {r}\n")
        results.append(f"{step}: {r}")

    # ③ 汇总:把所有步骤结果交给模型,生成最终答案
    summary_prompt = "以下是各步骤的执行结果,请汇总成给用户的最终回答:\n" + "\n".join(results)
    final = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": summary_prompt}],
    ).choices[0].message.content
    print("【最终答案】\n" + final)


if __name__ == "__main__":
    run("帮我把 AAPL、NVDA、TSLA 三只票按价格从高到低排序")