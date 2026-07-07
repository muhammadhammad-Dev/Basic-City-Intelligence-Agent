from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableLambda



### This parallel runable code use same "topics" as an input for different prompts
 
# short_prompt=ChatPromptTemplate.from_template(
#     "Explain {topic} shortly just  2 to 3 lines"
# )
# detailed_prompt=ChatPromptTemplate.from_template(
#     "Explain {topic} in detail"
# )
# model = ChatMistralAI(model='mistral-medium-3-5')
# parser=StrOutputParser()

# chain=RunnableParallel({
# "short":short_prompt | model | parser,
# "detail":detailed_prompt | model | parser
# })
# result=chain.invoke({"topic":"deep learning"})
# print(result)




### This parallel runable code use different "topics" as an input for diferent prompts
 
short_prompt=ChatPromptTemplate.from_template(
    "Explain {topic} shortly just  1 to 1 lines"
)
detailed_prompt=ChatPromptTemplate.from_template(
    "Explain {topic} in detail but 5 to 10 lines"
)
model = ChatMistralAI(model='mistral-medium-3-5')
parser=StrOutputParser()

chain=RunnableParallel({
"short":RunnableLambda(lambda x:x["short"])|short_prompt | model | parser,
"detail":RunnableLambda(lambda x:x["detail"])|detailed_prompt | model | parser
})
result=chain.invoke({
    "short":{"topic":"Deep learning"},
    "detail":{"topic":"Machine learning"}
})
print(result)