from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

import warnings
warnings.filterwarnings("ignore")


llm=ChatGroq(model='llama-3.1-8b-instant')

prompt=PromptTemplate(
    template="Tell me 5 interesting facts about {topic}",
    input_variables=['topic']
)
parser=StrOutputParser()

chains= prompt | llm | parser

response=chains.invoke({'topic':"the capital of France"})
print(response)

chains.get_graph().print_ascii()


# prompt_text=prompt.invoke({'topic':"the capital of France"})

# result=llm.invoke(prompt_text)
# print(result)