
import os
import requests
from dotenv import load_dotenv

from llm_client import (
    GeminiProvider,
    OllamaProvider,
    LLMClient
)

load_dotenv(override=True)

provider_name = input(
    "Choose provider (gemini/ollama): "
).strip().lower()


if provider_name == "gemini":

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found in .env")

    provider = GeminiProvider(api_key)

elif provider_name == "ollama":

    provider = OllamaProvider("llama3.2")

else:
    raise ValueError("Invalid provider selected")


client = LLMClient(provider)

prompt = input("Enter your question: ").strip()

if not prompt:
    raise ValueError("Please enter a question.")

try:
    answer = client.generate(prompt)

    print("\nLLM Response:")
    print(answer)

except requests.exceptions.RequestException as e:
    print("Ollama connection error:", e)

except Exception as e:
    print("Generation error:", e)
