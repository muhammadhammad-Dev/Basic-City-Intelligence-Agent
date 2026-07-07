from langchain.tools import tool

@tool   
def greeting_wala(name:str)-> str:      #type hints
    """Generate a greeting message for a user"""     #docstring
    return f"Assalam O Alaikum {name},kaise hain ap welcome to the AI WORLD"

result = greeting_wala.invoke({"name":"Ali"})
print(result)

print(greeting_wala.name)
print(greeting_wala.description)
print(greeting_wala.args)