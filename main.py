# Purpose : implementing agent tool calling without langchain, without SDk, by using ReAct prompt without function calling (Which is the Base for Agent reasoning - which we implementes via langchain and SDk)

# Regular expressions used to manually extract "Action:", "Action Input:", and "Final Answer:" from raw LLM text
import re
# Python's built-in reflection module used to inspect function parameters and docstrings for the prompt
import inspect
# Direct Python client for local Ollama (needed here only to send plain text prompts—NO native tool-calling API used)
import ollama

# Loads secret keys (like LANGSMITH_API_KEY) from your .env file into environment variables
from dotenv import load_dotenv
# Manually traces functions and LLM calls in LangSmith since we aren't using LangChain's automatic callbacks
from langsmith import traceable

# Reads the .env file immediately so LangSmith tracing credentials are active
load_dotenv()

# Safety limit so the agent doesn't get stuck in an infinite Thought -> Action -> Observation loop
MAX_ITERATIONS = 5
# Model name installed locally in Ollama
OLLAMA_MODEL = "qwen3:1.7b"


# Plain Python function wrapped with `@traceable` so LangSmith records its execution as a "tool" span
@traceable(run_type="tool", name="Get Product Price")
def get_product_price(product_name: str) -> float | str:
    """Get the price of a product in the catalog."""
    # Prints to terminal so you can observe local Python execution
    print(f" *** Executing get_product_price for: {product_name} ***")

    # Fake database of product prices
    mock_prices = {
        "laptop": 100000.00,
        "smartphone": 60000.00,
        "headphones": 2000.00,
    }
    # Looks up the product (ignoring casing/extra quotes) or returns a fallback message
    return mock_prices.get(product_name.strip().lower(), "Product not found.")


# Plain Python function wrapped with `@traceable` so LangSmith records its execution as a "tool" span
@traceable(run_type="tool", name="Apply Discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a given price and return the final price after discount.
    Available discount tiers: bronze, silver, gold
    """
    # FIX: Because ReAct parses `Action Input` from plain text, `price` arrives as a `str` (e.g., "100000.0").
    # In 07 & 08, JSON/Pydantic gave us a real `float`; here we must explicitly cast `float(price)`.
    price = float(price)

    # Logs the arguments parsed from the LLM's text output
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
    discount_percentage = discount_tiers.get(discount_tier.strip().lower(), 0)
    # Calculates the final price after discount
    discounted_price = price * (1 - discount_percentage / 100)
    # Rounds to 2 decimal places (e.g., 85000.0)
    return round(discounted_price, 2)


# Manual lookup dictionary mapping string tool names to actual Python functions
tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}


# WITHOUT NATIVE TOOL CALLING (no `@tool` and no `tools_for_llm` JSON schema):
# We build a plain-text menu of tools (`get_product_price(product_name: str) - Get the price...`)
# so we can paste it directly into the system/user prompt text.
def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # `__wrapped__` unwraps `@traceable` so `inspect.signature` sees `(product_name: str)` instead of `(*args, **kwargs)`
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        # Extracts parameter names and type hints as text
        signature = inspect.signature(original_function)
        # Extracts the function's docstring
        docstring = inspect.getdoc(tool_function) or ""
        # Formats one human-readable line per tool for the prompt
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(descriptions)


# Pre-builds the plain-text tool descriptions and comma-separated tool names to inject into `react_prompt`
tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

# THE CORE REACT PROMPT (Reason + Act):
# Instead of passing JSON tool schemas to an API, we teach the LLM a strict text template (`Thought / Action / Action Input / Observation`).
# The LLM isn't using native function-calling tokens—it is just completing text following this pattern.
# Prompt link : https://smith.langchain.com/hub/hwchase17/react/d15fe3c4?organizationId=1ce3b683-5855-48ea-8fc7-f0d21ccae13c&tab=0
react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""


# Wraps `ollama.chat()` in a LangSmith-traced helper.
# Notice: NO `tools=...` parameter is passed here! Ollama only sees plain text `messages`.
@traceable(name="Ollama Chat Model Initialization", run_type="llm")
def ollama_chat_traced(model, messages, options):
    # `think=False` disables Qwen3's hidden `<think>...</think>` tags so its visible output starts directly with `Thought:`
    return ollama.chat(model=model, messages=messages, options=options, think=False)


# Top-level trace grouping the entire ReAct text loop in LangSmith
@traceable(name="Ollama ReAct Agent Loop (No Tool Calling API)")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)

    # Injects the user's question into the ReAct prompt template
    prompt = react_prompt.format(question=question)
    # `scratchpad` is a single growing string that records every `Thought`, `Action`, and `Observation` across iterations
    scratchpad = ""

    # Starts the manual ReAct loop (Prompt -> Parse Text -> Run Python -> Append Observation -> Repeat)
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        # Combines the base ReAct instructions + everything that has happened so far into one giant prompt string
        full_prompt = prompt + scratchpad

        # CRITICAL STOP TOKEN TRICK:
        # `stop: ["\nObservation"]` forces the LLM to freeze the exact instant it finishes writing `Action Input: ...`.
        # Without this, the LLM would hallucinate its own fake `Observation:` instead of letting our Python code run the real tool!
        response = ollama_chat_traced(
            model=OLLAMA_MODEL,  # FIX: Uses `OLLAMA_MODEL` instead of undefined `MODEL`
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation"], "temperature": 0},
        )
        # Extracts the raw text completion generated by the LLM
        output = response.message.content
        print(f"LLM Output:\n{output}")

        # STEP 1 (CHECK FOR EXIT): Use regex to check if the LLM wrote `Final Answer: ...` in its text
        print("  [Parsing] Looking for Final Answer in LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            # Extracts everything after `Final Answer:` and returns it to the user
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        # STEP 2 (PARSE TOOL CALL FROM TEXT):
        # Unlike 07 & 08 where the API gave us structured `tool_calls`, here we scrape raw text using regex
        print("  [Parsing] Looking for Action and Action Input in LLM output...")
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        # If the LLM forgot to follow the `Action:` / `Action Input:` format, stop immediately
        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break

        # Extracts the tool name (e.g., "get_product_price") and raw argument text (e.g., "laptop" or "100000.0, gold")
        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"  [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # STEP 3 (CLEAN & SPLIT ARGUMENTS):
        # Splits comma-separated text into a list and strips accidental quotes or `key=` prefixes (e.g., `product_name="laptop"` -> `laptop`)
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        # STEP 4 (EXECUTE TOOL IN PYTHON):
        print(f"  [Tool Executing] {tool_name}({args})...")
        if tool_name not in tools:
            # Feeds a helpful error string back to the LLM if it hallucinated a nonexistent tool name
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            try:
                # Unpacks the list of string arguments (`*args`) into the matching Python function
                observation = str(tools[tool_name](*args))
            except Exception as e:
                # Feeds runtime errors (like wrong argument count/types) back to the LLM so it can self-correct
                observation = f"Error executing {tool_name}: {e}"

        print(f"  [Tool Result] {observation}")

        # STEP 5 (UPDATE SCRATCHPAD):
        # Appends the LLM's thought/action + our real Python `Observation:` + `Thought:` to continue the text completion on the next loop
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("--------Starting the ReAct Agent Loop (Pure Text Prompting)--------\n")
    result = run_agent("What is the price of a laptop after applying a gold discount?")