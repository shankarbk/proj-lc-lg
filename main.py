# Purpose : implementing agent tool calling without lang chain, by using ollama SDK and understanding what is langchain is doing under the hood.

# Loads key-value pairs from a local .env file into os.environ (e.g., LANGSMITH_API_KEY)
from dotenv import load_dotenv

# Decorator used to send execution spans, inputs, and outputs to LangSmith for observability
from langsmith import traceable

# Official lightweight Python client that communicates with your local Ollama server over HTTP (localhost:11434)
import ollama

# Reads .env immediately so LangSmith tracing credentials are active before any traced functions run
load_dotenv()

# Hard guard against infinite loops in case a small local model keeps requesting tools repeatedly
MAX_ITERATIONS = 5
# Exact model tag registered in your local Ollama instance (`ollama list`)
OLLAMA_MODEL = "qwen3:1.7b"


# Wraps the function so LangSmith records its latency, arguments, and return value as a "tool" span
@traceable(run_type="tool", name="Get Product Price")
def get_product_price(product_name: str) -> float | str:
    """Get the price of a product in the catalog."""
    # Prints directly to stdout so you can observe local execution in your terminal
    print(f" *** Executing get_product_price for: {product_name} ***")

    # In-memory lookup table simulating a database or external pricing API
    mock_prices = {
        "laptop": 100000.00,
        "smartphone": 60000.00,
        "headphones": 2000.00,
    }
    # Normalizes input casing to prevent lookup misses; returns a fallback string if absent
    return mock_prices.get(product_name.lower(), "Product not found.")


# Registers this function as a separate traceable tool span in LangSmith
@traceable(run_type="tool", name="Apply Discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a given price and return the final price after discount.
    Available discount tiers: bronze, silver, gold
    """
    # Logs the exact parsed arguments passed from the LLM's JSON output
    print(
        f"*** Executing apply_discount for price: {price} and tier: {discount_tier} ***"
    )

    # Maps tier names to percentage discounts
    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
    }
    # Defaults to 0% discount if the model passes an unrecognized tier name
    discount_percentage = discount_tiers.get(discount_tier.lower(), 0)
    # Calculates the post-discount price
    discounted_price = price * (1 - discount_percentage / 100)
    # Rounds to 2 decimal places to avoid floating-point precision artifacts (e.g., 1900.0000000000002)
    return round(discounted_price, 2)


# Under the hood, LangChain's @tool decorator inspects Python type hints and docstrings to build this exact JSON schema.
# Without LangChain, you define this contract manually so Ollama can inject it into the model's system prompt template.
tools_for_llm = [
    {
        # Tells the Ollama API this capability is a callable function
        "type": "function",
        # Nested dictionary required by Ollama's OpenAI-compatible tool specification
        "function": {
            # Identifier the LLM must emit when it decides to invoke this tool
            "name": "get_product_price",
            # Semantic description the LLM reads to decide *when* this tool is relevant
            "description": "Get the price of a product in the catalog.",
            # JSON Schema defining the expected argument structure
            "parameters": {
                # Indicates the arguments will be returned as a key-value JSON object
                "type": "object",
                # Maps each function parameter name to its expected JSON data type and description
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "The name of the product to get the price for.",
                    }
                },
                # Forces the model's constrained decoding/prompting to always include product_name
                "required": ["product_name"],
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
                        # JSON Schema uses "number" for both Python int and float
                        "type": "number",
                        "description": "The original price of the product.",
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier to apply (bronze, silver, gold).",
                    },
                },
                # Both parameters must be present in the generated JSON payload
                "required": ["price", "discount_tier"],
            },
        },
    },
]


# Logs every raw LLM inference call to LangSmith as an "llm" run, its for observability and debugging purposes
@traceable(name="Ollama Chat Model Initialization", run_type="llm")
def ollama_chat_trace(messages):
    # Sends a POST request to http://localhost:11434/api/chat with the full conversation history
    return ollama.chat(
        # Specifies which local GGUF model weights Ollama should run inference on
        model=OLLAMA_MODEL,
        # Passes the JSON schemas; Ollama formats these into Qwen's special <tools> prompt tokens
        tools=tools_for_llm,
        # Passed inside `options` (Ollama's runtime parameter dict); 0 makes token sampling deterministic
        options={"temperature": 0},
        # Sends the entire stateful message list (Ollama is stateless and has no built-in memory)
        messages=messages,
    )


# Top-level trace grouping all LLM calls and tool executions into a single parent trace tree
@traceable(name="Ollama Agent Loop with Tool Calling")
def run_agent(query: str):
    # Without LangChain's ToolExecutor/AgentExecutor, you manually map string names to Python callables
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }

    print(f"Query: {query}")
    print("=" * 60)

    # Manually initialize the conversation state; you are responsible for maintaining this list across turns
    messages = [
        {
            # System role sets behavioral rules and enforces sequential tool ordering for smaller models
            "role": "system",
            "content": (
                "You are a helpful assistant that can answer questions and perform actions using the provided tools. "
                "You have access to the following tools: get_product_price and apply_discount. "
                "Always call get_product_price first and wait for its result before calling apply_discount. "
                "Do not make up a number for the price of a product. If the product is not found, return 'Product not found.' "
                "If you don't know the answer, say 'I don't know' or 'I cannot answer that'. "
                "Return the pricing in Indian rupees (INR)."
            ),
        },
        # Appends the initial user prompt to start the conversation
        {"role": "user", "content": query},
    ]

    # The core ReAct / Agent loop: Reason -> Act -> Observe -> Repeat until a final text answer is produced
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"--------Iteration {iteration}--------")

        # 1. REASON: Send full message history to the local LLM and receive its next response
        response = ollama_chat_trace(messages=messages)
        # Extracts the Pydantic `Message` object from the ChatResponse wrapper
        ai_message = response.message
        # Ollama's server parses raw `<tool_call>` tokens from Qwen3 into structured `ToolCall` objects
        tool_calls = ai_message.tool_calls

        # Exit condition: If the model emitted no tool calls, it has synthesized the final human-readable answer
        if not tool_calls:
            print("=== No tool calls made. Final answer from the model ===")
            # Reads the final natural language response from `.content`
            final_text = ai_message.content
            print(f"Final Answer: {final_text}\n")
            return final_text

        # Crucial step: Append the assistant's tool-call request message to history so the model remembers what it asked for
        messages.append(ai_message)

        # 2. ACT: Iterate through every tool call requested by the model in this turn
        for tool_call in tool_calls:
            # Extracts the string name of the function (e.g., "get_product_price")
            tool_name = tool_call.function.name
            # Extracts the parsed Python dict of arguments (Ollama already deserializes the JSON string for you)
            tool_args = tool_call.function.arguments

            print(f"Tool Selected: {tool_name} with args: {tool_args}")

            # Looks up the actual Python function reference from your dispatch dictionary
            tool_to_use = tools_dict.get(tool_name)
            # Guards against hallucinated tool names that do not exist in your codebase
            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} not found.")

            # Executes the local Python function by unpacking the dictionary keys as keyword arguments
            observation = tool_to_use(**tool_args)
            print(f"Tool Result--> {observation}")

            # 3. OBSERVE: Feed the function's return value back into the conversation under the "tool" role
            # Note: Ollama identifies tool outputs by message sequence rather than OpenAI's `tool_call_id`
            messages.append(
                {
                    "role": "tool",
                    # Message content must always be serialized as a string
                    "content": str(observation),
                }
            )

    # Safety fallback triggered only if the loop exhausts MAX_ITERATIONS without reaching the `if not tool_calls:` exit
    print("ERROR: Max iterations reached without a final answer from the model.")
    return None


# Standard Python entry-point guard so importing this file doesn't trigger execution automatically
if __name__ == "__main__":
    print("--------Starting the agent loop (Ollama)--------\n")
    # Kicks off the loop: Iteration 1 fetches headphones price -> Iteration 2 applies bronze discount -> Iteration 3 answers
    run_agent("What is the price of a headphones and apply a bronze discount?")
