import tiktoken
import matplotlib.pyplot as plt
import numpy as np

# 1. 设置中文字体，防止画图时中文变成方框
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# 2. 加载两个不同代际的真实分词器（控制变量对比）
enc_old = tiktoken.get_encoding("cl100k_base")  # GPT-4 / 3.5 时代 (~100k 词表)
enc_new = tiktoken.get_encoding("o200k_base")   # GPT-4o 时代 (~200k 词表)

# 3. 设计 5 类代表性平行语料
samples = {
    "中文学术句": "大语言模型通过将文本切分为词元并进行自注意力计算来实现语义理解。",
    "英文对应句": "Large language models understand semantics by splitting text into tokens and computing self-attention.",
    "Python代码": "def bpe_merge(ids, pair, new_id):\n    return [new_id if (i, j) == pair else i for i, j in zip(ids, ids[1:])]",
    "数学与数字": "Attention(Q,K,V)=softmax(QK^T/sqrt(d_k))V, 20261217, 3.1415926535",
    "生僻/混合词": "Transformer架构下的Tokenization与Pruning技术在NLP中至关重要。"
}

print("=" * 75)
print("实验 1：cl100k_base vs o200k_base 多维度定量对比")
print("=" * 75)
print(f"{'类别':<10} | {'字节数':>6} | {'cl100k':>6} | {'o200k':>6} | {'压缩率(旧)':>10} | {'压缩率(新)':>10} | {'Token节省':>8}")
print("-" * 75)

labels, old_counts, new_counts = [], [], []
old_ratios, new_ratios = [], []

for name, text in samples.items():
    byte_len = len(text.encode("utf-8"))
    t_old = len(enc_old.encode(text))
    t_new = len(enc_new.encode(text))
    r_old = byte_len / t_old
    r_new = byte_len / t_new
    saving = (t_old - t_new) / t_old * 100

    labels.append(name)
    old_counts.append(t_old)
    new_counts.append(t_new)
    old_ratios.append(r_old)
    new_ratios.append(r_new)

    print(f"{name:<10} | {byte_len:>6} | {t_old:>6} | {t_new:>6} | {r_old:>10.2f} | {r_new:>10.2f} | {saving:>7.1f}%")

# 4. 异常案例与真实 Token 边界解剖
print("\n" + "=" * 75)
print("实验 2：反直觉切分案例（观察模型真正看到的“积木”）")
print("=" * 75)

edge_cases = [
    ("数不清的r", "strawberry"),
    ("小数点数字", "9.11 vs 9.9"),
    ("代码4空格缩进", "    return x"),
    ("中文分词", "token剪枝技术"),
]

for desc, text in edge_cases:
    ids = enc_old.encode(text)
    pieces = []
    for tid in ids:
        raw = enc_old.decode_single_token_bytes(tid)
        # 尝试解码为人类可读文本，如果只是半个汉字字节则显示原始 bytes
        try:
            pieces.append(repr(raw.decode("utf-8")))
        except UnicodeDecodeError:
            pieces.append(f"BYTES({raw.hex()})")
    print(f"[{desc}] 原文: {repr(text)}")
    print(f"  -> 共 {len(ids)} 个 Token | 切分结果: {' | '.join(pieces)}\n")

# 5. 绘制高清科研对比图（双子图：左边比数量，右边比压缩率）
x = np.arange(len(labels))
width = 0.36
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

color_old = "#4C72B0"  # 沉稳蓝
color_new = "#DD8452"  # 学术橙

# 左图：Token 数量（越低越省算力）
rects1 = ax1.bar(x - width/2, old_counts, width, label="cl100k_base (GPT-4)", color=color_old)
rects2 = ax1.bar(x + width/2, new_counts, width, label="o200k_base (GPT-4o)", color=color_new)
ax1.set_title("Token Count Comparison (Lower is Better)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Number of Tokens")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=15, fontsize=9)
ax1.legend(frameon=False, fontsize=9)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.bar_label(rects1, padding=2, fontsize=8)
ax1.bar_label(rects2, padding=2, fontsize=8)

# 右图：字节压缩率 Bytes/Token（越高信息密度越大）
rects3 = ax2.bar(x - width/2, old_ratios, width, label="cl100k_base (GPT-4)", color=color_old)
rects4 = ax2.bar(x + width/2, new_ratios, width, label="o200k_base (GPT-4o)", color=color_new)
ax2.set_title("Compression Ratio: Bytes / Token (Higher is Better)", fontsize=11, fontweight="bold")
ax2.set_ylabel("UTF-8 Bytes per Token")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=15, fontsize=9)
ax2.legend(frameon=False, fontsize=9)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.bar_label(rects3, fmt="%.2f", padding=2, fontsize=8)
ax2.bar_label(rects4, fmt="%.2f", padding=2, fontsize=8)

plt.tight_layout()
plt.savefig("exp1_tokenizer_comparison.png", dpi=300, bbox_inches="tight")
print("高清图表已保存至: exp1_tokenizer_comparison.png")