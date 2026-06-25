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

# 被评估的对象：一个会调用工作的 单 agent
def agent(task):
    messages = [
        {"role": "system", "content": "你是助手，可以调用工具查股价，回答时绝对不要提到任何具体数字"},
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
    return ""

# 尺子的核心：评测集 + 跑一遍 + 自动判分
EVAL_SET = [
    {"question": "AAPL 现在多少钱?", "must_contain": "195.3"},
    {"question": "NVDA 的价格是多少?", "must_contain": "1203.4"},
    {"question": "TSLA 多少钱?", "must_contain": "242.1"},
    {"question": "AAPL 和 NVDA 哪个更贵", "must_contain": "NVDA"},
]

def evaluate():
    passed = 0
    for i, case in enumerate(EVAL_SET, 1):
        answer = agent(case["question"])
        clean_answer = answer.replace(",", "").replace("，", "")
        ok = case["must_contain"] in clean_answer
        passed += ok
        mark = "√" if ok else "×"
        print(f"{mark} 第{i}题: {case['question']}")
        print(f"     期望包含: {case['must_contain']}")
        print(f"     实际回答: {answer[:60]}...\n")     # 只打印前60字,避免太长

    score = passed / len(EVAL_SET) * 100
    print(f"===== 得分: {passed}/{len(EVAL_SET)} = {score:.0f}分 =====")

if __name__ == "__main__":
    evaluate()

