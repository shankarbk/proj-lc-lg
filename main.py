# Purpose : Implementing an agent loop with tool calling using LangChain framework (models : Gemini & local Ollama)
# next repo "08_agent_loop_with_ollama_sdk_2", we'll implement the tool calling without langchain framework (only use ollama SDK), and understand what the langchain is doing under the hood.

# Loads secret keys (like GOOGLE_API_KEY, LANGSMITH_API_KEY) from your .env file into environment variables
from dotenv import load_dotenv
# LangChain factory that creates a unified chat model object regardless of provider (Gemini, Ollama, OpenAI, etc.)
from langchain.chat_models import init_chat_model
# LangChain decorator that converts a normal Python function into a `StructuredTool` with an auto-generated JSON schema
from langchain.tools import tool
# Provider-agnostic message classes that LangChain translates into each LLM's native format under the hood
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
# LangSmith decorator to log the entire agent loop as a single parent trace in the LangSmith UI
from langsmith import traceable

# Reads the .env file immediately so API keys and LangSmith tracing are active
load_dotenv()

# Safety limit so the agent doesn't get stuck calling tools forever
MAX_ITERATIONS = 5
# Model name installed locally in Ollama
OLLAMA_MODEL = "qwen3:1.7b"
# Cloud model name on Google Gemini
GEMINI_MODEL = "gemini-3.5-flash-lite"


# LANGCHAIN MAGIC #1: `@tool` inspects your function name, type hints (`product_name: str`), and docstring
# to automatically build a JSON schema AND automatically traces every tool call in LangSmith!
@tool
def get_product_price(product_name: str) -> float | str:
    """Get the price of a product in the catalog."""
    # Prints to your terminal so you can see when Python runs this function
    print(f" *** Executing get_product_price for: {product_name} ***")

    # Fake database of product prices
    mock_prices = {
        "laptop": 100000.00,
        "smartphone": 60000.00,
        "headphones": 2000.00,
    }
    # Looks up the product (ignoring uppercase/lowercase) or returns a fallback message
    return mock_prices.get(product_name.lower(), "Product not found.")


# LANGCHAIN MAGIC #1 (again): Converts `apply_discount` into a LangChain `StructuredTool` object
# You don't have to write any JSON dictionary by hand; LangChain reads `price: float` and `discount_tier: str`
@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a given price and return the final price after discount.
    Available discount tiers: bronze, silver, gold
    """
    # Logs the arguments the LLM decided to pass into this tool
    print(
        f"*** Executing apply_discount for price: {price} and tier: {discount_tier} ***"
    )

    # Discount percentages for each tier
    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
    }
    # Finds the discount % (defaults to 0 if tier isn't recognized)
    discount_percentage = discount_tiers.get(discount_tier.lower(), 0)
    # Calculates the final price after discount
    discounted_price = price * (1 - discount_percentage / 100)
    # Rounds to 2 decimal places (e.g., 1900.00)
    return round(discounted_price, 2)


# Wraps `run_agent` so all LLM calls and tool calls appear nested together inside LangSmith
@traceable(name="Langchain Agent Loop with Tool Calling")
def run_agent(query: str, use_ollama: bool = False):
    # Collects our LangChain `StructuredTool` objects into a list
    tools = [get_product_price, apply_discount]
    # Creates a lookup dictionary (`{"get_product_price": tool_obj, ...}`) using `.name` provided by `@tool`
    tools_dict = {t.name: t for t in tools}

    # LANGCHAIN MAGIC #2: `init_chat_model` lets you switch between local Ollama and cloud Gemini
    # using the exact same `.invoke()` interface—no need to learn two different SDKs
    if use_ollama:
        llm = init_chat_model(
            model=OLLAMA_MODEL,
            model_provider="ollama",  # Tells LangChain to use `langchain-ollama` under the hood
            temperature=0,            # 0 = deterministic answers (no randomness)
        )
    else:
        llm = init_chat_model(
            model=GEMINI_MODEL,
            model_provider="google_genai",  # Tells LangChain to use `langchain-google-genai` under the hood
            temperature=0,
        )

    # LANGCHAIN MAGIC #3: `.bind_tools(tools)` converts the `StructuredTool` objects into the exact
    # JSON schema format required by either Gemini OR Ollama and attaches them to every LLM call
    llm_with_tools = llm.bind_tools(tools)

    print(f"Query: {query}")
    print("=" * 60)

    # LANGCHAIN MAGIC #4: Standard message objects (`SystemMessage`, `HumanMessage`)
    # LangChain translates these into Ollama's `{"role": "system", ...}` dicts or Gemini's `Content` objects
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

    # Starts the manual agent loop (Think -> Act -> Observe -> Repeat)
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"--------Iteration {iteration}--------")
        # Sends all messages to the LLM and receives a standardized `AIMessage` back
        ai_message = llm_with_tools.invoke(messages)
        # LANGCHAIN MAGIC #5: `.tool_calls` is ALWAYS a clean Python list of dicts (`[{"name": ..., "args": ..., "id": ...}]`)
        # regardless of whether the raw response came from Gemini or Ollama
        tool_calls = ai_message.tool_calls

        # If the list is empty, the LLM didn't ask for any tools—it's ready to give the final answer
        if not tool_calls:
            print("=== No tool calls made. Final answer from the model ===")
            # `.text` is a LangChain helper property that extracts clean string text from the `AIMessage`
            final_text = ai_message.text
            print(f"Final Answer: {final_text}\n")
            return final_text

        # Adds the AI's tool-call request to chat history so the LLM remembers what it just asked to run
        messages.append(ai_message)

        # Loops through each tool the LLM requested in this turn
        for tool_call in tool_calls:
            # Extracts tool name, arguments dict, and unique tracking ID from LangChain's standardized dict
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")

            print(f"Tool Selected: {tool_name} with args: {tool_args}")

            # Finds the matching `StructuredTool` object in our dictionary
            tool_to_use = tools_dict.get(tool_name)
            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} not found.")

            # LANGCHAIN MAGIC #6: `.invoke(tool_args)` validates argument types via Pydantic, runs the Python
            # function, and automatically logs the input/output span to LangSmith
            observation = tool_to_use.invoke(tool_args)
            print(f"Tool Result--> {observation}")

            # LANGCHAIN MAGIC #7: `ToolMessage` links the result back to the exact `tool_call_id`
            # (crucial for Gemini/OpenAI APIs that require matching IDs between requests and results)
            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call_id)
            )

    # Runs only if the loop hits `MAX_ITERATIONS` without getting a final text answer
    print("ERROR: Max iterations reached without a final answer from the model.")
    return None


if __name__ == "__main__":
    # Runs the agent using local Ollama (`use_ollama=True`)
    print("--------Starting the agent loop (Ollama)--------\n")
    run_agent(
        "What is the price of a headphones and apply a bronze discount?",
        use_ollama=True,
    )

    run_agent(
        "What is the price of a laptop and apply a gold discount?",
        use_ollama=False,
    )