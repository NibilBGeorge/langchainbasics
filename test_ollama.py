# from langchain_ollama import Ollama
from langchain_ollama import OllamaLLM


llm = OllamaLLM(model="tinyllama")
response = llm.invoke('what is the capital of France?')
print(response)