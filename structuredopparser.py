from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# Model
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)

# ✅ Define the structured output using Pydantic
class Facts(BaseModel):
    fact_1: str = Field(..., description="Fact 1 about the topic")
    fact_2: str = Field(..., description="Fact 2 about the topic")
    fact_3: str = Field(..., description="Fact 3 about the topic")

parser = PydanticOutputParser(pydantic_object=Facts)

# Prompt with auto formatting instructions
template = PromptTemplate(
    template=(
        "Give 3 facts about {topic}.\n"
        "{format_instructions}"
    ),
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

# Chain: prompt → model → structured parser
chain = template | model | parser

result = chain.invoke({"topic": "black hole"})

print(result)
