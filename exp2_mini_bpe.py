import matplotlib.pyplot as plt

# 防止中文乱码
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# 1. 准备一段有重复模式的英文语料（相当于迷你版“训练数据”）
corpus = (
    "low low low low low lower lower "
    "newest newest newest newest newest newest "
    "widest widest widest token token token pruning pruning"
)

# 2. 把每个字符先转成底层数字（UTF-8 字节 0~255），这就是最初的 256 个基础 Token
ids = list(corpus.encode("utf-8"))
print(f"初始状态：共有 {len(ids)} 个单字节 Token")

# 核心函数 1：数一数每对相邻 Token 各自出现了多少次
def count_pairs(token_ids):
    counts = {}
    for a, b in zip(token_ids, token_ids[1:]):
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1
    return counts

# 核心函数 2：把出现次数最多的那一对相邻 Token，合并成一个新编号
def merge_pair(token_ids, pair, new_id):
    new_ids = []
    i = 0
    while i < len(token_ids):
        if i < len(token_ids) - 1 and token_ids[i] == pair[0] and token_ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2  # 合并掉了两个，往后跳两步
        else:
            new_ids.append(token_ids[i])
            i += 1
    return new_ids

# 3. 执行 20 轮 BPE 合并，记录每一轮“词表有多大”和“句子有多短”
num_merges = 20
vocab = {idx: bytes([idx]) for idx in range(256)}
lengths = [len(ids)]
vocab_sizes = [256]

print("\n开始手写 BPE 训练（前 15 次合并日志）：")
for step in range(1, num_merges + 1):
    counts = count_pairs(ids)
    if not counts:
        break
    # 找出出现次数最多的那一对
    best_pair = max(counts, key=counts.get)
    best_freq = counts[best_pair]
    new_id = 256 + step - 1

    # 执行合并并更新词表
    ids = merge_pair(ids, best_pair, new_id)
    vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

    # 记录曲线数据
    lengths.append(len(ids))
    vocab_sizes.append(256 + step)

    if step <= 15:
        left = vocab[best_pair[0]].decode("utf-8", errors="replace")
        right = vocab[best_pair[1]].decode("utf-8", errors="replace")
        merged = vocab[new_id].decode("utf-8", errors="replace")
        print(f"第 {step:2d} 轮: {repr(left)} + {repr(right)} -> {repr(merged):<10} (出现 {best_freq:2d} 次) | 序列剩余长度: {len(ids)}")

# 4. 画出科研里经典的 Trade-off 曲线：词表变大，序列变短
plt.figure(figsize=(7.5, 4.5), dpi=300)
plt.plot(vocab_sizes, lengths, marker="o", color="#2B6CB0", linewidth=2, markersize=5)
plt.title("BPE Training Trade-off: Vocab Size vs. Sequence Length", fontsize=11, fontweight="bold")
plt.xlabel("Vocabulary Size (词表大小)")
plt.ylabel("Sequence Length (Token 序列长度)")
plt.grid(linestyle="--", alpha=0.4)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("exp2_bpe_curve.png", dpi=300, bbox_inches="tight")
print(f"\n训练完成！序列长度从 {lengths[0]} 压缩到了 {lengths[-1]}，已保存图表: exp2_bpe_curve.png")