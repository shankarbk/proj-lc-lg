# Implementing an agent loop with tool calling using LangChain (Gemini & local Ollama)
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 5
OLLAMA_MODEL = "qwen3:1.7b"
GEMINI_MODEL = "gemini-3.5-flash-lite"


@tool
def get_product_price(product_name: str) -> float | str:
    """Get the price of a product in the catalog."""
    print(f" *** Executing get_product_price for: {product_name} ***")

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
    print(
        f"*** Executing apply_discount for price: {price} and tier: {discount_tier} ***"
    )

    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
    }
    discount_percentage = discount_tiers.get(discount_tier.lower(), 0)
    discounted_price = price * (1 - discount_percentage / 100)
    return round(discounted_price, 2)


@traceable(name="Langchain Agent Loop with Tool Calling")
def run_agent(query: str, use_ollama: bool = False):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    if use_ollama:
        llm = init_chat_model(
            model=OLLAMA_MODEL,
            model_provider="ollama",
            temperature=0,
        )
    else:
        llm = init_chat_model(
            model=GEMINI_MODEL,
            model_provider="google_genai",
            temperature=0,
        )

    llm_with_tools = llm.bind_tools(tools)

    print(f"Query: {query}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that can answer questions and perform actions using the provided tools. "
                "You have access to the following tools: get_product_price and apply_discount. "
                "Always call get_product_price first and wait for its result before calling apply_discount. "
                "Do not make up a number for the price of a product. If the product is not found, return 'Product not found.' "
                "If you don't know the answer, say 'I don't know' or 'I cannot answer that'. "
                "Return the pricing in Indian rupees (INR)."
            )
        ),
        HumanMessage(content=query),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"--------Iteration {iteration}--------")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # If no tool calls are made, return the final answer from the model
        if not tool_calls:
            print("=== No tool calls made. Final answer from the model ===")
            final_text = ai_message.text
            print(f"Final Answer: {final_text}\n")
            return final_text

        # Append the AI message containing all requested tool calls once
        messages.append(ai_message)

        # Execute every tool call in the batch so tool_call_ids stay balanced
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")

            print(f"Tool Selected: {tool_name} with args: {tool_args}")

            tool_to_use = tools_dict.get(tool_name)
            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} not found.")

            observation = tool_to_use.invoke(tool_args)
            print(f"Tool Result--> {observation}")

            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call_id)
            )

    print("ERROR: Max iterations reached without a final answer from the model.")
    return None


if __name__ == "__main__":
    # print("--------Starting the agent loop (Gemini)--------\n")
    # run_agent("What is the price of a laptop and apply a gold discount?", use_ollama=False)

    # print("--------Starting the agent loop (Gemini)--------\n")
    # run_agent("What is the price of a smartphone and apply a silver discount?", use_ollama=False)

    # Uncomment below to run with your local Ollama qwen3:1.7b model:
    print("--------Starting the agent loop (Ollama)--------\n")
    run_agent(
        "What is the price of a headphones and apply a bronze discount?",
        use_ollama=True,
    )
