from openai import OpenAI
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv(override=True)


client=OpenAI(
    api_key=os.getenv("OPENAI_API_KEY_CHAT"),
    base_url=os.getenv("OPENAI_BASE_URL_CHAT")
)

message1="我受到了召唤，我必须回应，一如既往"

resp=client.embeddings.create(
    model="embedding-2",
    input=message1
)

vec1=resp.data[0].embedding

message2="我被人招呼了，我得搭理，像以前一样"

resp=client.embeddings.create(
    model="embedding-2",
    input=message2
)

vec2=resp.data[0].embedding

dot_product=np.dot(vec1,vec2)
norm1=np.linalg.norm(vec1)
norm2=np.linalg.norm(vec2)

similarity =dot_product/(norm1*norm2)
print("the similarity between " ,message1," and ",message2,"is",similarity)
