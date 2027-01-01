from itertools import product

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
MAX_ITERATIONS = 10
MODEL='qwen3:0.6b'
load_dotenv()


@tool
def get_product_price(product: str) -> str:
    """
    look up for the price of prodcut in the catelog.
    """
    # Placeholder implementation
    print(f"executing get_product_price: {product}")
    prices = {"laptop": 999.99, "smartphone": 699.99, "headphones": 199.99}
    return prices.get(product.lower(), "Product not found")

    
@tool
def apply_discount(price: float, discount_tier:str) -> float:
    """
    Apply a discount discount tier to price and return the final price.
    Avaialble tiers: bornze,silver,gold,platinum
    """
    print(f"executing apply_discount: price={price}, discount_tier={discount_tier}")
    discount_percentages = {"bronze": 0, "silver": 5, "gold": 10, "platinum": 20}
    discount_percentage = discount_percentages.get(discount_tier.lower(), 0)
    discounted_price = price * (1 - discount_percentage / 100)
    return f"The discounted price is: ${discounted_price:.2f}"


def run_agent_loop(question:str):
    tools = [get_product_price, apply_discount]
    tool_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"ollama:{MODEL}",temperature=0.2)
    llm_with_tools = llm.bind_tools(tools)
    print(f"Question: {question} \n")

    messages = [SystemMessage(content="You are a helpful assistant that can answer questions and perform actions using tools."
                              "you have access to producr price lookup and discount application tools. "
                              "STRICT RULES: You must follow the following rules: "
                              "1. never guess or assume product prices, always use the get_product_price tool to look up prices. "
                              "2. only call the apply_discount tool after you have obtained the product price using get_product_price tool. "
                              "3.never calculate discount yourself using math, always use the apply_discount tool to calculate the discounted price. "
                              "if user doesnot specify a discount tier, ask the user to specify a discount tier before applying the discount. "),
                HumanMessage(content=question)]

    for iteration in range(MAX_ITERATIONS):
        print(f"Iteration {iteration + 1}:")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"AI Response: {ai_message.content}\n")
            return ai_message.content
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
        print(f" [tool selected] {tool_name} with args: {tool_args}")

        tool_to_use = tool_dict.get(tool_name)
        if tool_to_use is None:
            print(f"Error: Tool '{tool_name}' not found.")
            raise ValueError("Error: Tool not found.")
        observation = tool_to_use.invoke(tool_args)
        print(f" [tool observation] {observation}\n")
        messages.append(ai_message)
        messages.append(ToolMessage(content=observation, tool_call_id=tool_call_id))
    print("Max iterations reached without a final answer.")
    return None




if __name__ == "__main__":
    result = run_agent_loop('what is the price of laptop after executing gold discount')
