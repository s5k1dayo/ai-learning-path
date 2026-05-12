# AI 大模型学习路径

从零开始系统学习 AI 大模型应用开发，从调用对话 API 到独立搭建 RAG 私有知识库。

---

## 🎯 学习最终目标

1. **完整吃透 RAG 全链路**：文档加载 → 文本切分 → 向量化 → 向量库存储 → 语义检索 → LLM 生成回答
2. **独立搭建本地私有知识库**：课件 / 笔记 / 资料一键问答，支持多格式文档
3. **掌握大模型应用底层三大能力**：语言生成、语义编码、知识检索
4. **拥有可写入简历的高质量 AI 落地项目**

---

## 📁 项目结构

```
ailearing/
├── capture1/                    # 第一阶段：AI 大模型应用入门实战
│   ├── ai_helper.py             #   任务一：多轮上下文对话
│   ├── ai_embedding.py          #   任务二：Embedding 语义向量生成
│   ├── ai_reg_search.py         #   任务三：批量向量 + 余弦相似度 + 极简 RAG
│   └── coach.md                 #   阶段教程
│
├── capture2/                    # 第二阶段：入门级 RAG 开发实战
│   ├── coach.md                 #   阶段总览（2～3 个月学习路线）
│   ├── week1/                   #   第 1 周：RAG 基础认知 & 最简全链路跑通
│   │   ├── coach.md
│   │   ├── knowledge.txt
│   │   ├── rag_from_scratch.py  #   纯手写 RAG（理解底层）
│   │   └── rag_langchain.py     #   LangChain 版 RAG（感受封装）
│   └── week2/                   #   第 2 周：文档解析 & 文本切分
│       ├── coach.md
│       ├── knowledge.txt / .md / .pdf
│       └── task1_split_compare.py      # 固定切分 vs 递归切分对比 + 断句坑复现
│
└── README.md
```

---

## 📊 学习进度

### ✅ 第一阶段：AI 大模型应用入门（已完成）

| 任务 | 文件 | 核心能力 |
|------|------|----------|
| 任务一 | `ai_helper.py` | 多轮对话、上下文记忆、role 结构 |
| 任务二 | `ai_embedding.py` | Embedding 向量生成、语义数字化、余弦相似度 |
| 任务三 | `ai_reg_search.py` | 批量向量处理、相似度筛选、极简 RAG 知识库 |

### 🚧 第二阶段：入门级 RAG 开发实战（进行中）

| 周次 | 主题 | 状态 |
|------|------|------|
| 第 1 周 | RAG 基础认知 & 最简全链路跑通 | ✅ 已完成 |
| 第 2 周 | 本地文档解析 & 基础文本切分 | ✅ 已完成 |
| 第 3 周 | 入门向量化 & 开源嵌入模型使用 | ⬜ 待进行 |
| 第 4 周 | 轻量向量数据库基础使用 | ⬜ 待进行 |
| 第 5 周 | 基础检索策略 & 解决简单漏召回 | ⬜ 待进行 |
| 第 6 周 | RAG 专属提示词设计 | ⬜ 待进行 |
| 第 7 周 | 检索降噪 & 去除无效信息 | ⬜ 待进行 |
| 第 8 周 | 整合完整入门级 RAG 项目 | ⬜ 待进行 |
| 第 9 周 | 多格式文档适配 | ⬜ 待进行 |
| 第 10 周 | 简单问题优化 | ⬜ 待进行 |
| 第 11 周 | 项目轻量化部署 & 体验优化 | ⬜ 待进行 |
| 第 12 周 | 项目复盘 + 基础面试梳理 | ⬜ 待进行 |

---

## 🛠 技术栈

- **对话模型**：DeepSeek-V4（通过 OpenAI 兼容 API）
- **嵌入模型**：embedding-2
- **向量检索**：FAISS / Chroma、余弦相似度
- **RAG 框架**：LangChain（TextLoader / RecursiveCharacterTextSplitter / RetrievalQA）
- **文档处理**：markdown、PyMuPDF (fitz)
- **环境**：Python 3.x + python-dotenv

---

## 🚀 快速开始

```bash
# 1. 克隆仓库 & 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 2. 安装依赖
pip install openai langchain langchain-community langchain-text-splitters langchain-openai faiss-cpu python-dotenv markdown pymupdf numpy

# 3. 配置 API 密钥（在项目根目录创建 .env 文件）
# OPENAI_API_KEY_CHAT=你的key
# OPENAI_BASE_URL_CHAT=你的base_url
# OPENAI_API_KEY_EMB=你的key
# OPENAI_BASE_URL_EMB=你的base_url

# 4. 按阶段运行代码
python capture1/ai_helper.py          # 第一阶段：对话测试
python capture1/ai_embedding.py       # 第一阶段：向量生成
python capture1/ai_reg_search.py      # 第一阶段：极简 RAG
python capture2/week1/rag_langchain.py # 第二阶段：LangChain RAG
```

---

## 📝 学习理念

- **重概念理解，轻代码优化** — 搞清楚每一段代码对应哪一个 AI 能力
- **先手写底层，再看库封装** — 看懂原理后再享受框架的便利
- **按顺序递进** — 从语言生成 → 语义编码 → 知识检索，层层深入
