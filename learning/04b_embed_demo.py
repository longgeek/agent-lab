from sentence_transformers import SentenceTransformer, util

# 加载一个小型中文 embedding 模型
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

words = ["保守", "稳健", "激进"]
vecs = model.encode(words)  # 把三个词变成一串数字（向量）

# 比一比三个词之间的相似度：  数越大 = 意思越像

print("保守 vs 稳健", float(util.cos_sim(vecs[0], vecs[1])))
print("稳健 vs 激进", float(util.cos_sim(vecs[1], vecs[2])))