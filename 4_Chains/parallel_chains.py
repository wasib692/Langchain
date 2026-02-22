from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
load_dotenv()

import warnings
warnings.filterwarnings("ignore")


llm_1=ChatGroq(model='llama-3.1-8b-instant')
llm_2=ChatGroq(model='meta-llama/llama-guard-4-12b')


prompt_1=PromptTemplate(
    template="Generate simple and short notes from this text \n {text}",
    input_variables=['text']
)

prompt_2=PromptTemplate(
    template="Generate 2 Questions and answers from this text \n {text}",
    input_variables=['text']
)
prompt_final=PromptTemplate(
    template="Merge both notes and question/answers pairs, notes ->  \n {notes} \n question/answers -> \n {qna}",
    input_variables=['notes','qna']
)


parser=StrOutputParser()

parallel_chains= RunnableParallel({
    'notes': prompt_1 | llm_1 | parser,
    'qna': prompt_2 | llm_2 | parser
})
merge_chains= prompt_final | llm_1 | parser

chains=parallel_chains| merge_chains

text="""
Factors contributing to the Importance of Education in India

Eradicate the fickle of Unemployment

The substantial effect of illiteracy is ‘unemployment.’ Unemployment hinders the progress of a nation-leading to low standards of living and an increased crime rate.

India is stuck in a critical situation where almost 58 percent of unemployed graduates and 77 percent of the families are void of regular income. About 67 percent receive an annual income of less than 1.2 Lakh per anum.

In this circumstance, India cannot risk leaving any child illiterate, as it would push him towards a life of Unemployment and misery.

Removes Poverty

As India is one of the fastest-growing economies in 2020, poverty is on the decline in the country and is one of the greatest evils of illiteracy. Till the year 2012, India earned the appellation of homing the most significant number of poor in the world.

In India, nearly 70.6 Million people still live in abject poverty, and the way to discard the vicious cycle of poverty is through Education. Higher rates of literacy result in high access to employability, which in turn provides better living conditions.

Eradicates Casteism

The caste system is the world’s longest surviving social hierarchy in India. Caste-based discrimination cripples the path of sustainable development in India. A society that discriminates based on caste, creed, race, religion, or color remains entangled in the web of hatred, poverty, and inadequate resources.

The contributing factor to the prevalent orthodox customs is illiteracy. Education changes an individual’s perspective on caste discrimination. It makes an individual caste neutral with a progressive mindset that wills to contribute productively to the nation.

Economic Stability and Growth

Education is an integral tool that helps a nation to achieve economic growth and stability. India homes twenty million youths that graduate annually from various disciplines and set out to aid in the economic development of the nation.

Educating youth and adults reveals the hidden potential, which could lead India to the path of development.
"""
results=chains.invoke({'text':text})
print(results)

chains.get_graph().print_ascii()