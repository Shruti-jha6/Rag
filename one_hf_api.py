from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("tell me about humpty dumpty?")
print(result.content)
