#此版本为导入专业rag操作库的原理探索版
from dotenv import load_dotenv
import os

load_dotenv(override=True)

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

llm=ChatOpenAI(
    model="deepseek-v4-flash",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY_CHAT"),
    base_url=os.getenv("OPENAI_BASE_URL_CHAT")
)

embedding=OpenAIEmbeddings(
    model="embedding-2",
    api_key=os.getenv("OPENAI_API_KEY_EMB"),
    base_url=os.getenv("OPENAI_BASE_URL_EMB")
)

loader=TextLoader("knowledge.txt",encoding="utf-8")
docs=loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=30
)

split_docs=splitter.split_documents(docs)
print(f"splitting over,total parts:{len(split_docs)}")

vector_db=FAISS.from_documents(split_docs,embedding)
retriever=vector_db.as_retriever(k=2)

rag_chain=RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# ========== 5. 对比测试 ==========
question = "lk对我的评价"

# 5.1 纯大模型裸答
'''
ans_raw = llm.invoke(question)
print("===== 纯大模型裸回答 =====")
print(ans_raw.content)
'''

# 5.2 RAG 增强回答
rag_res = rag_chain.invoke(question)
print("\n===== RAG 检索增强回答 =====")
print(rag_res["result"])

# 打印检索到的参考原文
print("\n===== 检索召回的知识库片段 =====")
for doc in rag_res["source_documents"]:
    print(doc.page_content)

'''
运行结果展示:
splitting over,total parts:22
Warning: model not found. Using cl100k_base encoding.
Warning: model not found. Using cl100k_base encoding.

===== RAG 检索增强回答 =====
从对话记录来看，L.K.对你的评价是积极的，他认为你在地理方面有天赋，并曾表示想和你交朋友，但由于你之前的冷淡回应而感到有些遗憾。整体上，他对你是有好感和欣赏的。

===== 检索召回的知识库片段 =====
2023-09-10 21:10:48 '我'
不信

2023-09-10 21:11:22 'L.K'
不主动点哪有机会了

2023-09-10 21:11:41 '我'
啊这
2023-09-10 21:05:45 '我'
行

2023-09-10 21:06:10 'L.K'
之前想跟你交朋友你也不搭理我啊
2023-09-10 21:06:46 'L.K'
之前就发现你地理有点天赋

2023-09-10 21:06:49 'L.K'
想跟你认识一下
2023-09-10 21:15:33 '我'
所以你作业写完了吗

2023-09-10 21:16:33 'L.K'
并没有

2023-09-10 21:16:37 'L.K'
都背回来了
'''