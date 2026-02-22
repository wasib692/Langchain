from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

import warnings
warnings.filterwarnings("ignore")


llm=ChatGroq(model='llama-3.1-8b-instant')

prompt=PromptTemplate(
    template="I need 500 words report on {topic}",
    input_variables=['topic']
)

prompt_summary=PromptTemplate(
    template="Generate 3 point summary on {summary}",
    input_variables=['summary']
)


parser=StrOutputParser()

chains= prompt | llm | parser | prompt_summary | llm | parser

response=chains.invoke({'topic':"hockey"})
print(response)

chains.get_graph().print_ascii()