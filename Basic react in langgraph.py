from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
def fins_sum(x: int, y:int) -> int:
    """
    This function is used to add the two numbers and return thr sum.
    It take teow intergers as inputs and return an integer as output
    """
    return x+y

@tool
def find_product(x: int, y:int) -> int:
    """
        This function is used to product the two numbers and return the product.
        It take teow intergers as inputs and return an integer as output
        """
    return x*y

from langchain_openai import AzureChatOpenAI
from langchain_openai import AzureOpenAIEmbeddings
import os

#Setup the environment variables
os.environ["AZURE_OPENAI_API_KEY"]="KEY"
os.environ["AZURE_OPENAI_ENDPOINT"]="KEY"

#Setup the LLM
model = AzureChatOpenAI(
    azure_deployment="gpt-5.4-mini" ,
    api_version="2024-12-01-preview",
    model="gpt-4.5-mini"
)

#Setup the Embedding
embedding = AzureOpenAIEmbeddings(
    model="text-embedding-3-large",
    openai_api_version="2023-05-15"
)


agent_tools = [fins_sum, find_product]
system_prompt = "You are a helpful assistant that solves arithmetic questions by using tools when needed."

agent_graph = create_agent(
    model=model,
    tools=agent_tools,
    system_prompt=system_prompt,
    debug=True,
)

#Test the model
#response = llm.invoke("Hello, how are you?")
#print(response.content)

if __name__ == "__main__":
    #Example 1
    inputs = {"messages":[("user","what is the sum of 2 and 3 ?")]}

    result = agent_graph.invoke(inputs)

    #Get the final answer
    print(f"Agent returned : {result['messages'][-1].content} \n")

    print("Step by Step execution : ")
    for message in result['messages']:
        print(message.pretty_repr())

    #Example 2
    inputs = {"messages":[("user","What is 3 multipled by 2 and 5 + 1 ?")]}

    result = agent_graph.invoke(inputs)

    #Get the final answer
    print(f"Agent returned : {result['messages'][-1].content} \n")

    print("Step by Step execution : ")
    for message in result['messages']:
        print(message.pretty_repr())
