from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv(override=True)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_CHAT"),
    base_url=os.getenv("OPENAI_BASE_URL_CHAT")
)

messages=[{"role":"system","content":"你是一个简洁的AI助手，回答简短"}]
messages.append({"role":"user","content":"我叫叶无恙"})
response=client.chat.completions.create(
    model= "deepseek-v4-flash"	,
    messages=messages
)
print ("AI 回答： ")
res=response.choices[0].message.content
print(res)
print("消耗",response.usage.total_tokens)
messages.append({"role":"assistant","content":res})
messages.append({"role":"user","content":"我叫什么名字"})
response=client.chat.completions.create(
    model="deepseek-v4-flash"   ,  
    messages=messages
)

print ("AI 回答： ")
print(response.choices[0].message.content)
print("消耗",response.usage.total_tokens)

