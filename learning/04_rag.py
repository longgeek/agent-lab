import os
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

DOCS = [
    "内部代号 AAPL 指苹果,我们给它的风险评级是 B 级,适合稳健仓位。",
    "内部代号 NVDA 指英伟达,风险评级 A 级,波动大,仅限激进仓位。",
    "内部代号 TSLA 指特斯拉,风险评级 C 级,列入观察名单,暂不建议建仓。",
    "我们的交易时段是每个工作日 9:30 到 16:00,午休不停盘。",
]

# 准备 embedding 模型,并把每段资料的向量预先算好(只在启动时算一次)
embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
DOC_VECS = embedder.encode(DOCS)

# ★ 唯一改动:检索从"数共同字"换成"比向量意思"
def retrieve(question, docs, top_k=1):
    q_vec = embedder.encode(question)             # 问题也变成向量
    sims = util.cos_sim(q_vec, DOC_VECS)[0]        # 算问题 vs 每段资料的接近度
    ranked = sorted(range(len(docs)), key=lambda i: float(sims[i]), reverse=True)
    print("  [检索打分]", [f"{float(sims[i]):.2f}" for i in range(len(docs))])  # 看每段的分,方便你观察
    return [docs[i] for i in ranked[:top_k]]       # 取最接近的 top_k 段

def answer(question):
    relevant = retrieve(question, DOCS)
    context = "\n".join(relevant)
    messages = [
        {"role": "system",
         "content": "只能根据下面【资料】回答,资料里没有的就说\"资料里没有\"。\n\n【资料】\n" + context},
        {"role": "user", "content": question},
    ]
    resp = client.chat.completions.create(model="deepseek-chat", messages=messages)
    print("=== 塞进纸条的资料 ===\n" + context)
    print("\n=== 模型回答 ===\n" + resp.choices[0].message.content)

# 关键测试:问"保守",资料里写的是"稳健",字面对不上,看向量能不能找对
answer("哪只票适合稳健仓位?")
