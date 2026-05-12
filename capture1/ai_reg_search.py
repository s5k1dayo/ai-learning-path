from openai import OpenAI
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv(override=True)

client=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_EMB"),
    base_url=os.getenv("OPENAI_BASE_URL_EMB")
)

knowledge_list = [
    "源氏擅长近战斩击，拥有影和拔刀大招，机动性极强。",
    "半藏是岛田家族弓箭手，能够释放蓄力箭与巨龙风暴。",
    "法老之鹰依靠喷射背包高空作战，主要使用火箭榴弹输出。",
    "天使拥有单体治疗与增伤增攻buff，是经典辅助英雄。",
    "安娜是远距离狙击奶，可用睡眠针和生物手雷限制敌人。",
    "莱因哈特手持巨盾，负责前排挡伤害，保护己方队友。",
    "路霸拥有钩锁控制与近距离高爆发，生存能力极强。",
    "猎空依靠闪现回溯技能高速拉扯，骚扰敌方后排脆皮。",
    "黑百合是狙击刺客，擅长远距离秒杀关键目标。",
    "破坏球依靠变形与滚动机制，灵活绕后打乱敌方阵型。",
    "莫伊拉兼具持续治疗与腐蚀伤害，自保能力十分优秀。",
    "雾子可以治疗队友，同时提供高速位移与群体增益。"
]

response =client.embeddings.create(
    input=knowledge_list,
    model="embedding-2"
)

emb_list=[data.embedding for data in response.data]

question="源氏和黑百合在远距离谁厉害？"

res1=client.embeddings.create(
    input=question,
    model="embedding-2"
)

vec1=res1.data[0].embedding
norm1=np.linalg.norm(vec1)

result=[]
similarities=[]

for i in range(len(emb_list)):
    dot_product=np.dot(vec1,emb_list[i])
    norm2=np.linalg.norm(emb_list[i])
    similarity=dot_product/(norm1*norm2)
    similarities.append(similarity)
    if similarity>=0.5 :
        result.append(i)

for i in result:
    print(knowledge_list[i])
    print("similarity = ",similarities[i],"\n")