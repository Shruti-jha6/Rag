from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

load_dotenv()

# LLM endpoint config
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    temperature=0.3
)

# Wrap in Chat interface
model = ChatHuggingFace(llm=llm)

# Create the output parser
parser = StrOutputParser()

# Chain model → parser
chain = model | parser

# Invoke
result = chain.invoke("tell me about humpty dumpty?")
print(result)
