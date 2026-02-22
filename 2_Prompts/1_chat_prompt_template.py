from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from dotenv import load_dotenv


load_dotenv()

prompt=ChatPromptTemplate(
        [
            ('system','you are a helpulful mathematician'),
            MessagesPlaceholder(variable_name="history"),
            ('human','{question}')
        ]
)
history=[("human", "what's 5 + 2"), ("ai", "5 + 2 is 7"),
         ("human", "add 3 to that"), ("ai", "3 +7 is 10")]


chat_groq = ChatGroq(model='llama-3.1-8b-instant')
while True:
    user_question = input("Ask a question (or type 'exit' to quit): ")
    if user_question=='exit':
        print("Exiting...")
        break

    formatted_prompt=prompt.invoke(
        {
            "history": history,
            "question": user_question
        }
    )

    response=chat_groq.invoke(formatted_prompt)

    print(response.content)

    # saving msg in history
    history.append(("human", user_question))
    history.append(("ai", response.content))




# if user_question=='exit':
#     print("Exiting...")
#     break

# chat_groq = ChatGroq(model='llama-3.1-8b-instant')
# print("*"*20)
# response=chat_groq.invoke(formatted_prompt)
# print(response.content)
# history.append([("human", "now multiply that by 4"),('ai',response.content)])
