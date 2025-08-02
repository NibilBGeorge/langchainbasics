from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
# from langchain.chains import LLMChain
from langchain.chains import SimpleSequentialChain

# 1️⃣ Load your local model
llm = OllamaLLM(model='tinyllama')

# 2️⃣ Create a prompt template with a variable

prompt = PromptTemplate(
    input_variables = ["topic"],
    template = "Write a short motivational quote about {topic}."
)

# 3️⃣ Create the chain

chain = prompt | llm

# 4️⃣ Run the chain with a dynamic input

responce = chain.invoke({"topic":"never giving up"})
print(responce)


