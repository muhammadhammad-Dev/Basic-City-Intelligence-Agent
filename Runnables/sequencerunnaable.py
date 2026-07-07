from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt=ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)
model = ChatMistralAI(model='mistral-medium-3-5')
parser=StrOutputParser()
chain=prompt|model|parser
result=chain.invoke({"topic":"Deep learning"})
print(result)
