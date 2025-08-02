from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableMap


# #  load model
# llm = OllamaLLM(model = "tinyllama")

# #  first prompt: suggest resturant name

# name_prompt = PromptTemplate(
#     input_variables= ['cuisine'],
#     template = 'I want to open a restaurant for {cuisine} food. Suggest a fancy name for this. only one name,no extra words. '
# )

# #  second prompt: use the name to get menu items
# food_prompt = PromptTemplate(
#     input_variables=["Restuarant_name"],
#     template=(
#         "You are a chef for the restaurant named {Restuarant_name}. "
#         "List 10 popular Indian dishes that could be on the menu. "
#         "ONLY output the dish names as a comma-separated list. "
#         "Do not include any extra explanation or restaurant names."
#     )
# )


# #  chain step 1: cuisine -> name
# name_chain = name_prompt | llm
# #  Chain step 2: Name -> Menu
# # We need to transform the output of the first LLM step to the input of the second prompte.runnables import RunnableLambda

# from langchain_core.runnables import RunnableLambda

# get_name = RunnableLambda(lambda x: {'Restuarant_name': x})

# # Build final chain: input -> name_chain -> transform -> food_prompt -> llm

# chain  =  name_chain | get_name | food_prompt | llm

# # Run it

# responce = chain.invoke({'cuisine': 'Indian'})
# print(responce)



llm = OllamaLLM(model="tinyllama")

# Name generation
name_prompt = PromptTemplate(
    input_variables=["Cuisine"],
    template="""
Suggest a fancy, unique name for a {Cuisine} restaurant.
Answer ONLY with the name. Do NOT explain.
"""
)

# Menu generation
food_prompt = PromptTemplate(
    input_variables=["Restaurant_name"],
    template="""
You are the chef at {Restaurant_name}.
List exactly 10 dish names for the menu.
Output ONLY the names, comma-separated, NO numbers, NO explanation.
"""
)

name_chain = name_prompt | llm

# Extract clean name
get_name = RunnableLambda(lambda x: {"Restaurant_name": x.strip()})

menu_chain = food_prompt | llm | RunnableLambda(
    lambda x: [dish.strip() for dish in x.split(",")]
)

# Combine
full_chain = RunnableMap({
    "Restaurant_Name": name_chain,
    "Menu_Items": name_chain | get_name | menu_chain
})

result = full_chain.invoke({"Cuisine": "Indian"})
print(result)
