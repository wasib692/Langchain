from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()


import warnings
warnings.filterwarnings('ignore')


def test_chat_groq():
    # chat_groq = ChatGroq(model='qwen/qwen3-32b')
    chat_groq = ChatGroq(model='llama-3.1-8b-instant')
    response = chat_groq.invoke("What is the capital of France?")
    print(response.content)

test_chat_groq()