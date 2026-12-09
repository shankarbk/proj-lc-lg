# Purpose : implementing agent tool calling without lang chain, by using ollama SDK and understanding what is langchain is doing under the hood.

# Loads secret keys (like LANGSMITH_API_KEY) from your .env file into environment variables
from dotenv import load_dotenv
# Without LangChain's `@tool` auto-tracing, we import `@traceable` directly to manually trace functions in LangSmith
from langsmith import traceable
# Direct, low-level Python client that talks ONLY to your local Ollama server (http://localhost:11434)
# (Unlike `init_chat_model`, this cannot switch to Gemini)
import ollama

# Reads the .env file immediately so LangSmith tracing credentials are active
load_dotenv()

# Safety limit so the agent doesn't get stuck calling tools forever
MAX_ITERATIONS = 5
# Model name installed locally in Ollama
OLLAMA_MODEL = "qwen3:1.7b"


# WITHOUT LANGCHAIN (@tool): We must manually add `@traceable(run_type="tool")` if we want LangSmith
# to record this function call, because this is now just a plain Python function
@traceable(run_type="tool", name="Get Product Price")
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


# WITHOUT LANGCHAIN (@tool): Again, just a regular Python function wrapped manually for LangSmith tracing
@traceable(run_type="tool", name="Apply Discount")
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


# WITHOUT LANGCHAIN (`@tool` + `.bind_tools()`):
# LangChain builds this JSON schema automatically from your Python function.
# Without LangChain, we write the raw JSON schema by hand so Ollama knows what tools exist and what arguments they take.
tools_for_llm = [
    {
        "type": "function",  # Tells Ollama this tool is a callable function
        "function": {
            "name": "get_product_price",  # Must match the exact Python function name
            "description": "Get the price of a product in the catalog.",  # Helps the LLM decide when to pick this tool
            "parameters": {
                "type": "object",  # Arguments will be returned as a JSON object
                "properties": {
                    "product_name": {
                        "type": "string",  # Replaces Python's `: str` type hint
                        "description": "The name of the product to get the price for.",
                    }
                },
                "required": ["product_name"],  # Tells the LLM this argument cannot be skipped
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a given price and return the final price after discount. Available discount tiers: bronze, silver, gold",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",  # Replaces Python's `: float` type hint
                        "description": "The original price of the product.",
                    },
                    "discount_tier": {
                        "type": "string",  # Replaces Python's `: str` type hint
                        "description": "The discount tier to apply (bronze, silver, gold).",
                    },
                },
                "required": ["price", "discount_tier"],  # Both arguments are mandatory
            },
        },
    },
]


# WITHOUT LANGCHAIN (`init_chat_model`): LangChain automatically traces every `.invoke()` call to LangSmith.
# Here, we wrap `ollama.chat()` in our own helper function with `@traceable(run_type="llm")` so LangSmith still sees it.
@traceable(name="Ollama Chat Model Initialization", run_type="llm")
def ollama_chat_trace(messages):
    # Sends a direct HTTP POST request to local Ollama (`http://localhost:11434/api/chat`)
    return ollama.chat(
        model=OLLAMA_MODEL,            # Which local model weights to run
        tools=tools_for_llm,           # Injects our manual JSON tool definitions into Qwen's prompt template
        options={"temperature": 0},    # Note: Ollama puts `temperature` inside an `options` dict (unlike LangChain)
        messages=messages,             # Sends the full chat history list on every turn
    )


# Wraps the outer loop so all LLM and tool traces group together under one parent trace in LangSmith
@traceable(name="Ollama Agent Loop with Tool Calling")
def run_agent(query: str):
    # WITHOUT LANGCHAIN (`@tool`): Plain functions don't have a `.name` attribute,
    # so we manually map string names to our actual Python functions
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }

    print(f"Query: {query}")
    print("=" * 60)

    # WITHOUT LANGCHAIN (`SystemMessage`, `HumanMessage`):
    # LangChain message classes compile down to raw Python dictionaries like `{"role": ..., "content": ...}`.
    # Here we construct those raw dictionaries directly.
    messages = [
        {
            "role": "system",  # Equivalent to LangChain's `SystemMessage(...)`
            "content": (
                "You are a helpful assistant that can answer questions and perform actions using the provided tools. "
                "You have access to the following tools: get_product_price and apply_discount. "
                "Always call get_product_price first and wait for its result before calling apply_discount. "
                "Do not make up a number for the price of a product. If the product is not found, return 'Product not found.' "
                "If you don't know the answer, say 'I don't know' or 'I cannot answer that'. "
                "Return the pricing in Indian rupees (INR)."
            ),
        },
        {"role": "user", "content": query},  # Equivalent to LangChain's `HumanMessage(content=query)`
    ]

    # Starts the manual agent loop (Think -> Act -> Observe -> Repeat)
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"--------Iteration {iteration}--------")

        # Calls our traced Ollama wrapper (replaces `llm_with_tools.invoke(messages)`)
        response = ollama_chat_trace(messages=messages)
        # Extracts Ollama's native `Message` object from the HTTP response
        ai_message = response.message
        # Extracts Ollama's list of `ToolCall` objects (or `None` if the model didn't call any tools)
        tool_calls = ai_message.tool_calls

        # If `tool_calls` is empty/None, the model is done calling tools and produced a final answer
        if not tool_calls:
            print("=== No tool calls made. Final answer from the model ===")
            # Note: Ollama uses `.content` instead of LangChain's `.text`
            final_text = ai_message.content
            print(f"Final Answer: {final_text}\n")
            return final_text

        # Appends the assistant's `Message` (containing the tool call request) to the conversation history
        messages.append(ai_message)

        # Loops through each tool call requested by Ollama in this turn
        for tool_call in tool_calls:
            # Note: Ollama returns objects (`tool_call.function.name`), whereas LangChain normalizes them to dicts (`tool_call.get("name")`)
            tool_name = tool_call.function.name
            # Ollama already parses the JSON arguments into a Python dict (`{"product_name": "headphones"}`)
            tool_args = tool_call.function.arguments

            print(f"Tool Selected: {tool_name} with args: {tool_args}")

            # Finds the matching Python function in our dictionary
            tool_to_use = tools_dict.get(tool_name)
            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} not found.")

            # WITHOUT LANGCHAIN (`tool.invoke(tool_args)`):
            # We call the Python function directly by unpacking the dictionary (`**tool_args`)
            observation = tool_to_use(**tool_args)
            print(f"Tool Result--> {observation}")

            # WITHOUT LANGCHAIN (`ToolMessage(..., tool_call_id=...)`):
            # `ToolMessage` compiles down to `{"role": "tool", "content": ...}`.
            # Note: Ollama doesn't use `tool_call_id`—it matches tool results purely by order in the list.
            messages.append(
                {
                    "role": "tool",
                    "content": str(observation),
                }
            )

    # Runs only if the loop hits `MAX_ITERATIONS` without getting a final text answer
    print("ERROR: Max iterations reached without a final answer from the model.")
    return None


if __name__ == "__main__":
    # Runs the exact same query using only the raw Ollama Python SDK
    print("--------Starting the agent loop (Ollama)--------\n")
    run_agent("What is the price of a headphones and apply a bronze discount?")
