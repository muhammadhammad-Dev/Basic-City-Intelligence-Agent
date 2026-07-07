from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnablePassthrough

code_prompt=ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}")
])
explain_code=ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant who explains code in simple terms"),
    ("human", "Explain the following code in simple words:\n{code}")
])

model = ChatMistralAI(model='mistral-medium-3-5')
parser=StrOutputParser()

seq=code_prompt|model|parser
seq2=RunnableParallel({
   "code":RunnablePassthrough(),
   "explanation":explain_code|model|parser
})
chain=seq|seq2
result=chain.invoke("Write a code on a pallindrom in python")
print(result["code"])
print(result["explanation"])