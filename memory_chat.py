# from langchain_ollama import OllamaLLM

# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_core.runnables import RunnableLambda, RunnablePassthrough
# from langchain.memory import ConversationBufferMemory


# # llm
# llm = OllamaLLM(model = "Tinyllama")

# # memory store

# memory = ConversationBufferMemory(return_messages=True)

# # Prompt template with memory

# prompt = ChatPromptTemplate.from_messages([
#     ("system", "you are a helpful assistant."),
#     MessagesPlaceholder(variable_name = "history"),
#     ("human","{input}"),
# ])

# # ✅ Chain: prompt | llm
# chain = (RunnablePassthrough.assign(
#     history = RunnableLambda(lambda _: memory.load_memory_variables({})["history"])
# ) 
# | prompt
# |llm
# )

# # Run chain

# print("Type 'exit' to quit.")
# while True:
#     user_input = input("you: ")
#     if user_input.lower() == "exit":
#         break
#     response = chain.invoke({"input": user_input})
#     print("Bot: ", response)
#     memory.save_context({"input": user_input}, {"output": response})




from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain.memory import ConversationBufferMemory

llm = OllamaLLM(model="Tinyllama")
memory = ConversationBufferMemory(return_messages=True)

user_name = None

def build_prompt(name):
    if name:
        sys_msg = f"""
You are a helpful AI assistant.
The user's name is {name}.
You are not a human — you do not have a name.
Do not say you have a name.
Always address the user as {name}.
"""
    else:
        sys_msg = "You are a helpful assistant."
    return ChatPromptTemplate.from_messages([
        ("system", sys_msg.strip()),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
prompt = build_prompt(user_name)

chain = (
    RunnablePassthrough.assign(
        history=RunnableLambda(lambda _: memory.load_memory_variables({})["history"])
    )
    | prompt
    | llm
)

print("Type 'exit' to quit.")
while True:
    user_input = input("you: ")
    if user_input.lower() == "exit":
        break

    # If user says "my name is..."
    if "my name is" in user_input.lower():
        user_name = user_input.split("my name is")[-1].strip()
        print(f"[Assistant: Got it! I'll remember your name is {user_name}]")
        prompt = build_prompt(user_name)

    response = chain.invoke({"input": user_input})
    print("Bot:", response)
    memory.save_context({"input": user_input}, {"output": response})
