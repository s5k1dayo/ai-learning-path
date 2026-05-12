# 第1周：RAG 基础认知 & 最简全链路跑通

## 本周目标

从零搞懂 RAG 是什么、为什么需要它，并**跑通一条最简全链路**：
文档加载 → 文本切分 → 向量化 → 向量库存储 → 语义检索 → 大模型生成回答。

完成本周后你应该能：

- 用自己的话解释 RAG 解决了纯大模型的什么问题
- 手写代码实现整套简化流程（不依赖 LangChain）
- 用 LangChain 一行链式调用跑通同一套流程
- 对比"纯大模型裸答"和"RAG 增强回答"的差距

---

## 学习内容

### 1. 什么是 RAG？为什么需要它？

| 对比 | 纯大模型 | RAG |
| ------ | --------- | ----- |
| 知识来源 | 训练数据（有截止日期） | 你给的外部文档（可随时更新） |
| 回答依据 | 参数记忆（可能记错/编造） | 检索到的原文片段（可溯源） |
| 隐私 | 数据进云端 | 本地跑，数据不出本机 |
| 幻觉控制 | 靠 prompt 约束，不稳定 | 限定"只根据资料回答"，大幅减少幻觉 |

**一句话**：RAG = 检索（Retrieval）+ 增强（Augmented）+ 生成（Generation）。先搜相关原文，再把原文塞进 prompt 让大模型"照着念"，而不是让大模型凭空回忆。

### 2. RAG 全链路五步走

```
[知识库文档]
     │
     ▼
① 文档加载 ── 把 TXT/MD/PDF 读成字符串
     │
     ▼
② 文本切分 ── 把长文档切成小块（chunk）
     │
     ▼
③ 向量化 ──── 每个 chunk → 一个向量（embedding）
     │
     ▼
④ 向量入库 ── 向量存进 FAISS/Chroma，建索引
     │
     ▼
⑤ 检索+生成 ─ 用户问题转向量 → 搜最相似的 N 个 chunk → 喂给 LLM 回答
```

### 3. 本周两份代码的关系

| 文件 | 做法 | 目的 |
|------|------|------|
| `rag_from_scratch.py` | 纯手写：手动分块、调 embedding API、手写余弦相似度、手动构造 prompt | 理解每一步在干什么 |
| `rag_langchain.py` | 调 LangChain：TextLoader → RecursiveCharacterTextSplitter → FAISS → RetrievalQA | 感受库封装后的简洁 |

**先读懂手写版，再看 LangChain 版。** 手写版懂了，LangChain 那些黑盒调用你才知道底层在干什么。

### 4. 核心技术点速查

**Embedding（向量化）**：把一段文字映射成一个固定长度的浮点数数组。语义相近的文字 → 向量在空间中距离近。
```
"今天天气真好" → [0.12, -0.34, 0.78, ...]  (1536维)
"今天阳光明媚" → [0.11, -0.32, 0.75, ...]  ← 距离很近
"明天有考试"   → [-0.45, 0.67, -0.23, ...] ← 距离很远
```

**余弦相似度**：衡量两个向量"方向"有多接近，值域 [-1, 1]，越接近 1 越相似。

**Top-K 检索**：从向量库里找相似度最高的 K 个 chunk，作为给 LLM 的参考资料。

---

## 本周必做任务

### 任务一：手写 RAG 全链路（不依赖任何 RAG 库）

**产出文件**：`rag_from_scratch.py`

**要求**：

1. 用 `openai` 库调 embedding API，自己写 `cosine_similarity`（手写向量点积+模长计算）
2. 手写 `split_text` 固定长度切分函数
3. 手写 `retrieve`：遍历所有 chunk 的向量，和问题向量算相似度，Top-K 排序
4. 手写 `ask_llm`：把检索到的 chunk 拼接进 prompt，加约束"只根据资料回答，不能瞎编"，调 LLM 生成回答
5. 用 `knowledge.txt` 跑通完整链路，验证能正确回答

### 任务二：用 LangChain 重写同一条链路

**产出文件**：`rag_langchain.py`

**要求**：

1. 用 `TextLoader` 代替手写的 `open()` 加载
2. 用 `RecursiveCharacterTextSplitter` 代替手写的 `split_text`
3. 用 `FAISS.from_documents` 代替手写的向量存储+检索
4. 用 `RetrievalQA.from_chain_type` 代替手写的 prompt 拼接+LLM 调用
5. 回答：同样的功能，LangChain 版少了多少行代码？代价是什么？

### 任务三：纯大模型 vs RAG 对比实验

**要求**：

1. 用同一个问题分别调纯 LLM（不带知识库）和 RAG（带 `knowledge.txt`）
2. 记录两次回答，对比差异
3. 回答：对于 `knowledge.txt` 里的私人对话内容，纯 LLM 能答出来吗？为什么？RAG 能答对吗？

---

## 掌握要点（面试/理解自查）

> 以下问题你应该能在本周结束时用自己的话回答：

1. **大模型"幻觉"是什么？RAG 为什么能减轻幻觉？**
2. **从用户提问到 RAG 给出回答，数据流经了哪几个步骤？**
3. **embedding 模型是干什么的？为什么不能直接用字符串匹配代替？**
4. **FAISS 在你代码里扮演什么角色？它和普通数据库有什么区别？**
5. **如果 knowledge.txt 里根本没有相关内容，RAG 会怎么回答？（提示：看 prompt 里"不能自己瞎编"那句）**

---

## 本周学习节奏建议

| 天 | 内容 |
| ---- | ------ |
| Day 1-2 | 读 coach.md，搞懂"RAG 是什么、为什么需要"，理解五步流程图 |
| Day 3-4 | **完成任务一**：逐行读懂 `rag_from_scratch.py`，画出数据流向 |
| Day 5-6 | **完成任务二**：对比 LangChain 版，找到每个抽象层对应手写版的哪个步骤 |
| Day 7 | **完成任务三**：跑纯 LLM vs RAG 对比实验，用 5 个"掌握要点"自查 |

---

## 环境依赖

```
pip install langchain langchain-community langchain-text-splitters langchain-openai faiss-cpu python-dotenv
```

`.env` 文件配置（已创建）：

```
OPENAI_API_KEY_CHAT=你的key
OPENAI_BASE_URL_CHAT=你的base_url
OPENAI_API_KEY_EMB=你的key
OPENAI_BASE_URL_EMB=你的base_url
```

---

## 拓展（选做）

- 把 `knowledge.txt` 换成你自己的课程笔记，看看 RAG 能答出什么
- 尝试把 `chunk_size` 从 100 改成 50 / 200，观察检索结果变化
- 把 `k=2` 改成 `k=5`，观察回答是否更准确
