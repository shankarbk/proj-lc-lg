# Implementing an agent loop with tool calling using LangChain and Ollama LLMs (local models)
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 5
MODEL = "qwen3:1.7b"
# MODEL = "gemma3:270m"


@tool
def get_product_price(product_name: str) -> float | str:
    """Get the price of a product in the catalog."""
    print(f" *** Executing get_product_price for: {product_name} ***")

    # Return numeric floats so apply_discount can perform math on the output
    mock_prices = {
        "laptop": 100000.00,
        "smartphone": 60000.00,
        "headphones": 2000.00,
    }
    return mock_prices.get(product_name.lower(), "Product not found.")


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a given price and return the final price after discount.
    Available discount tiers: bronze, silver, gold
    """
    print(f"*** Executing apply_discount for price: {price} and tier: {discount_tier} ***")

    # Renamed dict to 'discount_tiers' so it doesn't overwrite the 'discount_tier' argument
    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
    }
    discount_percentage = discount_tiers.get(discount_tier.lower(), 0)
    discounted_price = price * (1 - discount_percentage / 100)
    return round(discounted_price, 2)

# impementing agent loop

@traceable(name="Langchain Agent Loop with Tool Calling")
def run_agent(query: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    # Specify model_provider="ollama" for local Ollama models
    llm = init_chat_model(model=MODEL, model_provider="ollama", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Query: {query}")
    print("=" * 60)

    messages = [
        SystemMessage(
            # This long System content requied, because the open-weight (Open source  using locally : qwen3:1.7b) LLMs, 
            # they can hallucinate the price of the product
            content="You are a helpful assistant that can answer questions and perform actions using the provided tools."
            "you have access to the following tools: get_product_price and apply_discount. Use them as needed to answer the user's query."
            "If you need to get the price of a product, use the get_product_price tool. If you need to apply a discount to a price, use the apply_discount tool."
            "If you don't know the answer, you can say 'I don't know' or 'I cannot answer that'."
            "do not make-up a number for the price of a product. If the product is not found, return 'Product not found.'"
            "Return the pricing in Indian rupees (INR)."
        ),  
        HumanMessage(content=query)
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"--------Iteration {iteration}--------")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # If no tool calls are made, return the final answer from the model
        if not tool_calls:
            print("=== No tool calls made. Final answer from the model ===")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process the only first tool call for simplicity
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Tool Selected: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found.")

        observation = tool_to_use.invoke(tool_args)
        print(f"Tool Result--> {observation}")

        # Append the tool call and observation to the messages for the next iteration because the model needs to know what happened in the previous iteration
        # which helps to avoid hallucinations and make better decisions in the next iteration
        messages.append(ai_message)  # Append the AI message with the tool call
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))  # Append the observation from the tool

    print("ERROR : Max iterations reached without a final answer from the model.")
    return None


if __name__ == "__main__":
    print("--------Starting the agent loop--------\n")
    user_query = "What is the price of a laptop and apply a gold discount?"
    run_agent(user_query)

    # print("--------Starting the agent loop--------\n")
    # user_query = "What is the price of a smartphone and apply a silver discount?"
    # run_agent(user_query)