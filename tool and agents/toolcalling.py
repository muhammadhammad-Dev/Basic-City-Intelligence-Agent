from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool 
from langchain_core.messages import HumanMessage,ToolMessage
from rich import print 

#1 creating a tool 
@tool
def get_length(text:str)->int:
    """Returns the number of character in a given text
    """
    return len(text)

tools={
    "get_length":get_length
}
model=ChatMistralAI(model="mistral-medium-3-5")



#tool binding 
model_with_tool=model.bind_tools([get_length])

message=[]
prompt=input("You : ")
query=HumanMessage(prompt)
message.append(query)

#tool calling
result=model_with_tool.invoke(message)
message.append(result)

if result.tool_calls:
    tool_call=result.tool_calls[0]
    tool_name=tool_call["name"]
    tool_result=tools[tool_name].invoke(tool_call)
    message.append(tool_result)
    final_result=model_with_tool.invoke(message)
    print(final_result.content)
else:
    print(result.content)
