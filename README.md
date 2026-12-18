# token-pruning-study
# Tokenization 与 Token 剪枝初探

本项目为 2026 级课题组招新（二面）学习与实测实验代码及图表归档。

## 实验内容

### 1. 跨编码器定量对比（`exp1_compare_tokenizers.py`）
- 基于 `openai/tiktoken` 对比 `cl100k_base` 与 `o200k_base` 在 5 类文本上的 Token 数量与字节压缩率（Bytes / Token）。
- 解剖了 `strawberry`、`9.11 vs 9.9`、`    return x` 及 `token剪枝技术` 的真实字节切分边界。

[exp1_tokenizer_comparison.png]

### 2. 简化版 BPE 本地复现（`exp2_mini_bpe.py`）
- 纯 Python 实现 UTF-8 字节级 BPE 合并循环（执行 20 轮合并），测试序列长度从 **128 压缩至 32（压缩率 75.0%）**。

[exp2_bpe_curve.png]

## 运行环境
- Python 3.13 (64-bit)
- 依赖：`tiktoken`、`matplotlib`、`numpy`

## 说明
实验批量测试与绘图脚本在 AI 辅助下编写，全部实验均在本地真实运行验证并整理分析。
