import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

MEMORY_FILE = "memory.json"
SYSTEM_PROMPT = {"role": "system", "content": "你是助手，记住用户告诉过你的事。"}

# 记忆：只有两个动作，读、写
def load_memory():
    """启动时，有存档就读回来，没有就只放一条 system 提示词"""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return [SYSTEM_PROMPT]


def save_memory(messages):
    """存盘：直接写，messages 里全是普通字典，无需转换"""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)


def chat(user_input):
    # 读回历史
    messages = load_memory()
    messages.append({"role": "user", "content": user_input})

    # 拿 ai 的回复
    resp = client.chat.completions.create(model="deepseek-chat", messages=messages)


    reply = resp.choices[0].message.content

    # 把回答也记录
    messages.append({"role": "assistant", "content": reply})
    save_memory(messages)
    return reply

if __name__ == "__main__":
    import sys
    question = sys.argv[1] if len(sys.argv) > 1 else "你好"
    print(chat(question))