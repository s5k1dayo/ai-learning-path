from openai import OpenAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
import os
import markdown
import fitz

load_dotenv(override=True)

llm=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_CHAT"),
    base_url=os.getenv("OPENAI_BASE_URL_CHAT")
)
embedding=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_EMB"),
    base_url=os.getenv("OPENAI_BASE_URL_EMB")
)

def fixed_split(text,chunk_size=200,cover=30):
    chunks=[]
    chunk_head=0
    chunk_tail=200
    while chunk_tail<len(text):
        chunks.append(text[chunk_head:chunk_tail])
        chunk_head=chunk_head+chunk_size-cover
        chunk_tail=chunk_head+chunk_size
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
    result=[]
    for i in range(len(emb_res)):
        kno_vec=emb_res[i]
        sim=cosine_similarity(kno_vec,que_vec)
        if sim>0.6:
            result.append(i)
    return result


with open ("./knowledge.md","r",encoding="utf-8") as f:
    textmd=f.read()
'''
print("\n======knowledge.md ======= \n")
print(textmd[:100])
'''


with open("./knowledge.txt","r",encoding="utf-8") as f:
    textxt=f.read()
'''
print("\n======knowledge.txt ======= \n")
print(textxt[:100])
'''

doc=fitz.open("./knowledge.pdf")
textpdf=""
for page in doc:
    textpdf+=page.get_text()
'''
print("\n======knowledge.pdf ======= \n")
print(textpdf[:100])
'''

chunks=fixed_split(textxt)
'''
print("========chunks========")
for chunk in chunks[:2]:
    print(chunk,"\n\n")
'''

emb_res=[]
for chunk in chunks:
    emb_res.append(get_embedding(chunk))

question=input("you:")
res_chunk=retrieve(emb_res,question)

knowledge=[chunks[idx] for idx in res_chunk]
knowledge_str="\n \n".join(knowledge)
prompt=f'''
你要根据下面的资料回答问题，不能自己瞎编。
资料：
{knowledge_str}
问题：{question}
'''

res=llm.chat.completions.create(
    model="deepseek-v4-pro",
    messages=[{"role":"user","content":prompt}]
)

print("=============fixed length splitter==============")

answer=res.choices[0].message.content
print(f"AI: {answer}\n")
print("\n依据：",knowledge_str)

print("=============lang chain splitter==============")

splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30,
    separators=["\n\n","\n","。","！","？","，"," ",""]
)

chunks_lang=splitter.split_text(textxt)
emb_res_lang=[]
for chunk in chunks_lang:
    emb_res_lang.append(get_embedding(chunk))

res_chunk_lang=retrieve(emb_res_lang,question)
knowledge_lang=[chunks_lang[idx] for idx in res_chunk_lang]
knowledge_lang_str="\n \n".join(knowledge_lang)

prompt=f'''
你要根据下面的资料回答问题，不能自己瞎编。
资料：
{knowledge_lang_str}
问题：{question}
'''

res=llm.chat.completions.create(
    model="deepseek-v4-pro",
    messages=[{"role":"user","content":prompt}]
)

answer=res.choices[0].message.content
print(f"AI: {answer}\n")
print("\n依据：",knowledge_lang_str)