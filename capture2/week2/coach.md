# 第2周：本地文档解析 & 基础文本切分

## 本周目标

从「只会读 TXT」升级到能处理多种文档格式，并**深刻理解文本切分的好坏直接决定 RAG 回答质量**。

完成本周后你应该能：

- 读取 TXT、Markdown、简单 PDF 三种格式
- 手写固定长度切分，理解它为什么粗暴
- 用 LangChain 的 `RecursiveCharacterTextSplitter` 做递归切分
- 肉眼对比两种切分的效果差异
- 亲手复现"一句话被劈两半"的新手经典坑

---

## 学习内容

### 1. 文档加载：不止 TXT

| 格式 | 工具 | 难度 |
| ------ | ------ | ------ |
| TXT | Python 原生 `open()` | 已会 |
| Markdown | `pip install markdown` → `markdown.markdown()` 转纯文本再加载 | 简单 |
| PDF | `pip install pymupdf`（fitz）→ `page.get_text()` 逐页提取 | 中等 |

**本周只需要处理 TXT 和 Markdown。** PDF 在第 9 周深入，本周只做了解。

### 2. 固定长度切分（Fixed-length Splitting）

```python
def fixed_split(text, chunk_size=200):
    """每 chunk_size 个字符一刀，不管句子是否完整"""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks
```

**核心问题**：切分位置完全随机，可能在句子中间、甚至在词中间一刀劈开。这就是下面任务二要复现的坑。

### 3. 递归字符切分（Recursive Character Splitting）

LangChain 的 `RecursiveCharacterTextSplitter` 是新手最常用的切分器，它按优先级逐级切：

```
"\n\n"（段落）→ "\n"（换行）→ " "（空格）→ ""（字符）
```

规则是：**先找最大的分隔符切**，如果切完后 chunk 还太大，再用下一级分隔符继续切。这样能尽量保证句子/段落的完整性。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,      # 每个块最多 100 字符
    chunk_overlap=30,    # 相邻块重叠 30 字符（防关键信息卡在边界）
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""]
)
```

### 4. 核心概念：chunk_overlap（重叠窗口）

假设 `chunk_size=100, chunk_overlap=20`：

```
chunk_0: [  0 ~ 100  ]
chunk_1:      [ 80 ~ 180 ]
chunk_2:           [ 160 ~ 260 ]
```

为什么需要 overlap？**防止一个完整意思恰好被卡在两个 chunk 之间**。

---

## 本周必做任务

### 任务：固定切分 vs 递归切分——直观对比 + 复现经典断句坑

**目标**：用同一份长文档分别跑固定切分和递归切分，直观对比切分效果，同时复现「句子被劈两半」的新手经典坑。

**材料**：多格式文档（`knowledge.txt` / `knowledge.md` / `knowledge.pdf`）。

**步骤**：

1. 加载 TXT、Markdown、PDF 三种格式文档
2. 用固定长度切分（chunk_size=200，含重叠）处理文本 → 向量化 → 检索 → LLM 回答
3. 用 RecursiveCharacterTextSplitter 递归切分（chunk_size=200, overlap=30）处理同一文本 → 向量化 → 检索 → LLM 回答
4. 对比两种切分方式下：检索召回的依据片段完整度、AI 回答质量
5. 观察：**固定切分会把一句话劈成两半，递归切分自动在句子边界处切分，保持句子完整**
6. **思考**：如果 RAG 检索到的知识片段只有半句话，大模型看到半句话能正确回答吗？

**代码文件**：`task1_split_compare.py`（一份代码同时完成固定切分和递归切分的对比）

---

## 掌握要点（面试/理解自查）

> 以下问题你应该能在本周结束时用自己的话回答：

1. **为什么不能把整篇文档一次性喂给大模型？**（关键词：context window、成本、噪声）
2. **chunk_size 设太大有什么问题？设太小有什么问题？**
3. **chunk_overlap 是干什么的？设 0 会怎样？设太大（接近 chunk_size）会怎样？**
4. **聊天记录、课堂笔记、技术文档——这三种文档分别适合怎样的切分策略？**
5. **递归切分的 separators 列表的顺序为什么重要？**

---

## 本周学习节奏建议

| 天 | 内容 |
| ---- | ------ |
| Day 1-2 | 阅读理解本周 coach.md，搞懂"为什么需要切分" |
| Day 3-6 | **完成任务**：写 `task1_split_compare.py`，对比固定切分和递归切分效果，复现断句坑 |
| Day 7 | 复盘：用上面 5 个"掌握要点"自查，记录自己踩的坑 |

---

## 拓展（选做）

- 尝试用 `pip install pymupdf` 读取一份 PDF 课件，看看提取出来的文本长什么样
- 尝试把 `chunk_size` 从 50 改到 500，观察切分效果的变化曲线
- 尝试调整 `separators` 的顺序（比如把 `"。"` 提到 `"\n"` 前面），观察对中文文档的影响
