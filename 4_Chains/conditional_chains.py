from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel,Field
from typing import Literal
from dotenv import load_dotenv
load_dotenv()

import warnings
warnings.filterwarnings("ignore")


llm=ChatGroq(model='llama-3.1-8b-instant')


class Sentiment(BaseModel):
    sentiment: Literal['pos','neg','neutral'] = Field(description="The sentiment of the text, can be either pos, neg or neutral")

# rule-based classification chain
# prompt=PromptTemplate(
#     template="Classify this sentiment as either pos,neg or neither \n {sentiment} \n {format_instructions}",
#     input_variables=['sentiment'],
#     partial_variables={'format_instructions':PydanticOutputParser(pydantic_object=Sentiment).get_format_instructions()}
# )
prompt=PromptTemplate(
    template="""Classify the sentiment of the following text strictly as:
- 'pos' if it expresses clear positive emotion toward a product, service, or experience
- 'neg' if it expresses clear negative emotion
- 'neutral' if it's a general statement, fact, or not clearly directed at anything specific

Text: {sentiment}

{format_instructions}""",
    input_variables=['sentiment'],
    partial_variables={'format_instructions': PydanticOutputParser(pydantic_object=Sentiment).get_format_instructions()}
)
parser_2=PydanticOutputParser(pydantic_object=Sentiment)
classification_chain= prompt | llm | parser_2


# conditional reply chain
prompt_pos=PromptTemplate(
    template="Write a reply if the sentiment is positive: \n {text}", 
    input_variables=['text']
)   
prompt_neg=PromptTemplate(
    template="Write a reply if the sentiment is negative: \n {text}",
    input_variables=['text']
)

pos_chain= prompt_pos | llm | StrOutputParser()
neg_chain= prompt_neg | llm | StrOutputParser()

reply_chain=RunnableBranch(
    (lambda x: x.sentiment=='pos',pos_chain),
    (lambda x: x.sentiment=='neg',neg_chain),
    RunnableLambda(lambda x: "The sentiment is neutral, no reply needed")
)

chain= classification_chain | reply_chain

result=chain.invoke({'sentiment':"I love this product!"})
print(result) # pos

result=chain.invoke({'sentiment':"I didn't love this product!"})
print(result) # neg

result=chain.invoke({'sentiment':"Sun rises from the east."})
print(result) # neutral

chain.get_graph().print_ascii()