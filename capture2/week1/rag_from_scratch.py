#此版本为纯手写的基础功能实现版,明显效果很差
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np

load_dotenv(override=True)

llm=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_CHAT"),
    base_url=os.getenv("OPENAI_BASE_URL_CHAT")
)
embedding=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_EMB"),
    base_url=os.getenv("OPENAI_BASE_URL_EMB")
)

def load_txt(file_name):
    with open(file_name,'r',encoding='utf-8') as f:
        text=f.read()
    return text

def split_text(text,chunk_size=200,chunk_overlap=30):
    chunks=[]
    start=0
    text_len=len(text)
    while start<text_len:
        chunk=text[start:start+chunk_size]
        start=start+chunk_size-chunk_overlap
        chunks.append(chunk)
    return chunks

def get_embedding(chunk):
    res=embedding.embeddings.create(
        model="embedding-2",
        input=chunk
    )
    return res.data[0].embedding

def cosine_similarity(kno_vec,que_vec):
    dot_product=np.dot(kno_vec,que_vec)
    norm1=np.linalg.norm(kno_vec)
    norm2=np.linalg.norm(que_vec)
    similarity=dot_product/(norm1*norm2)
    return similarity

def retrieve(emb_res,question):
    que_vec=get_embedding(question)
    sim_list=[]
    for i in range(len(emb_res)):
        kno_vec=emb_res[i]
        sim=cosine_similarity(kno_vec,que_vec)
        sim_list.append([i,sim])
    scored=sorted(sim_list,key=lambda x:x[1],reverse=True)
    res_chunk=scored[:2]
    return res_chunk

def ask_llm(question,res_chunk,chunks):
    knowledge=[chunks[idx[0]] for idx in res_chunk[:2]]
    for i in res_chunk[:2]:
        print(f"依据:\n{chunks[i[0]]}\n相似度:{i[1]}")
    knowledge_str="\n".join(knowledge)
    prompt = f"""
你要根据下面的资料回答问题，不能自己瞎编。

资料：
{knowledge_str}

问题：{question}
回答：
"""
    res=llm.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role":"user","content":prompt}]
    )
    return res.choices[0].message.content

text=load_txt("knowledge.txt")
chunks=split_text(text,100,30)
emb_res=[]
for chunk in chunks:
    vec=get_embedding(chunk)
    emb_res.append(vec)
question="LK对我的评价"
print(f"提问:{question}")
res_chunk=retrieve(emb_res,question)
answer=ask_llm(question,res_chunk,chunks)
print(f"AI回复:{answer}")

'''
结果展示:
提问:LK对我的评价
依据:
2023-09-10 21:09:29 'L.K'
其实也分人

2023-09-10 21:09:34 '我'
比较放的开

2023-09-10 21:09:40 'L.K'
遇e变i

2023-
相似度:0.47331684303983734
依据:
'
你俩是那种关系对吧

2023-09-10 21:04:06 'L.K'
真的不是

2023-09-10 21:04:31 'L.K'
是的话出门被创

2023-09-10 21:04:58 
相似度:0.47077081506941887
AI回复:根据对话内容，LK对“我”的评价是：认为“我”比较放得开，属于外向（e）类型，而LK自己则会遇到外向的人变得内向（遇e变i）。
'''