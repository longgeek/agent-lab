# -*- coding: utf-8 -*-

import os                                    # 1
from dotenv import load_dotenv               # 2
from openai import OpenAI                     # 3

load_dotenv()                                # 4

client = OpenAI(                             # 5
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

messages = [                                 # 6
    {"role": "system", "content": "你是一个简洁的助手,回答不超过两句话。"},
    {"role": "user",   "content": "用一句话解释什么是 token。"},
]

resp = client.chat.completions.create(       # 7
    model="deepseek-chat",
    messages=messages,
)

print("模型回复:", resp.choices[0].message.content)   # 8
print("token 用量:", resp.usage)                       # 9

resp2 = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "我刚才问你的是什么?"}],
)
print("第二次回复:", resp2.choices[0].message.content)
