from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# Same model as earlier
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)

# JSON Output Parser
parser = JsonOutputParser()

# Prompt Template with parser instructions
template = PromptTemplate(
    template=(
        "Give me 5 facts about {topic}.\n"
        "{format_instructions}"
    ),
    input_variables=["topic"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)


# Chain: prompt → model → parser
chain = template | model | parser

# if we dont want to use chains
#prompt= template.format()
# res=model.invoke(prompt)
# result=parser.parse(res.content)

# Run
result = chain.invoke({"topic": "black hole"})

print(result)
