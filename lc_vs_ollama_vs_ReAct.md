# Evolution of an Agent Loop: LangChain vs. Ollama SDK vs. Pure ReAct Prompting

This guide compares three ways of building the **exact same AI agent**—peeling back one layer of abstraction at a time to show what frameworks and modern LLM APIs actually do under the hood.

---

## High-Level Architecture Comparison

| Feature / Mechanism | `07_agent_loop_with_langchain` | `08_agent_loop_with_ollama_sdk_2` | `09_agent_loop_with_react_prompt_3` |
| :--- | :--- | :--- | :--- |
| **Abstraction Level** | High (Framework + Native Tool Calling) | Medium (Raw SDK + Native Tool Calling) | Lowest (Plain Text Prompting + Regex) |
| **Model Provider Portability** | Multi-provider (`Gemini` & `Ollama` via `init_chat_model`) | Single-provider (`Ollama` only) | Any text-completion / chat LLM |
| **How Tools Are Defined** | `@tool` decorator auto-generates JSON schema from type hints & docstrings | Manually written nested JSON schema (`tools_for_llm`) | `inspect.signature()` formats plain text descriptions into the prompt |
| **How Tools Are Passed to LLM** | `llm.bind_tools(tools)` | `ollama.chat(..., tools=tools_for_llm)` | Pasted directly inside the prompt string (`{tool_descriptions}`) |
| **How LLM Requests a Tool** | Structured `AIMessage.tool_calls` list of dicts | Structured `response.message.tool_calls` objects | Raw text lines (`Action:` and `Action Input:`) |
| **How Tool Calls Are Parsed** | Handled automatically by LangChain | Handled automatically by Ollama's server parser | Manually scraped from raw text using `re.search()` (Regex) |
| **Argument Types Received** | Validated Python types (`float`, `str`) via Pydantic | Deserialized JSON types (`float`, `str`) | Raw strings (`"100000.0"`) split by commas—must cast manually |
| **Stopping the LLM Mid-Turn** | Native `tool_calls` stop signal from model weights | Native `tool_calls` stop signal from model weights | Manual `stop: ["\nObservation"]` token so LLM doesn't hallucinate results |
| **Conversation Memory** | List of message objects (`SystemMessage`, `HumanMessage`, `ToolMessage`) | List of raw dicts (`{"role": "system" / "user" / "tool", ...}`) | One giant growing string (`prompt + scratchpad`) |
| **LangSmith Observability** | Automatic for `@tool` and `init_chat_model`; `@traceable` on loop | Manual `@traceable` required on every tool, LLM call, and loop | Manual `@traceable` required on every tool, LLM call, and loop |

---

## Step-by-Step Code Diffs: What Changes at Each Layer?

### 1. From `07` (LangChain) $\rightarrow$ `08` (Ollama SDK)
*Removing the framework while keeping Native Tool Calling.*

* **Imports & Model Setup:**
  * **07:** `init_chat_model(model=..., model_provider="google_genai" | "ollama")` lets you swap cloud Gemini and local Ollama with a boolean flag.
  * **08:** `import ollama` locks you into `ollama.chat(...)`, and `temperature=0` moves inside `options={"temperature": 0}`.
* **Tool Schema Generation:**
  * **07:** `@tool` reads `def get_product_price(product_name: str)` and builds the JSON schema automatically.
  * **08:** You must write the `tools_for_llm = [{"type": "function", "function": {...}}]` JSON dictionary by hand.
* **Message History & Tool Results:**
  * **07:** Uses `SystemMessage`, `HumanMessage`, and `ToolMessage(content=..., tool_call_id=...)`.
  * **08:** Uses plain dictionaries (`{"role": "tool", "content": str(observation)}`) and accesses object attributes (`tool_call.function.name` and `ai_message.content`) instead of LangChain's `.get("name")` and `.text`.

---

### 2. From `08` (Ollama SDK) $\rightarrow$ `09` (Pure ReAct Prompting)
*Removing Native Tool Calling APIs to reveal how early agents reasoned using pure text.*

* **No `tools` API Parameter:**
  * **08:** Passes `tools=tools_for_llm` to `ollama.chat()`. Ollama's backend injects special model-specific tokens (like Qwen's `<tool_call>`) and parses the JSON response for you.
  * **09:** Passes **no `tools` parameter at all**. Instead, `get_tool_descriptions()` uses Python's `inspect` module to turn function signatures into plain text inside `react_prompt`.
* **Structured Objects vs. Regex Text Scraping:**
  * **08:** `ai_message.tool_calls` guarantees a structured tool name and dictionary of arguments.
  * **09:** The LLM simply generates plain text (`Thought:`, `Action:`, `Action Input:`). Your code has to scrape those lines with `re.search(r"Action:\s*(.+)", output)`, split arguments on commas (`,`), and manually cast strings to floats (`float(price)`).
* **The `stop` Token Trick (`stop: ["\nObservation"]`):**
  * **08:** The model inherently stops generating tokens once it emits a tool call.
  * **09:** Because the LLM is just predicting next words in a text pattern, it *would* keep writing `Observation: 100000.0` (hallucinating the tool output!) unless you explicitly set `options={"stop": ["\nObservation"]}` to pause generation while Python runs the real function.
* **Message List vs. String `scratchpad`:**
  * **08:** Appends discrete `assistant` and `tool` messages to a `messages` list.
  * **09:** Sends a single `"user"` message every iteration made of `prompt + scratchpad`, concatenating every `Thought`, `Action`, and `Observation` into one continuous text document.

---

## When Should You Use Which?

1. **Use `07` (LangChain / LangGraph)** in production apps where you want multi-model support (Gemini, OpenAI, Ollama), automatic schema generation, Pydantic validation, and built-in LangSmith tracing.
2. **Use `08` (Native SDK Tool Calling)** when you want zero framework overhead, maximum control over API payloads, and reliable structured JSON tool calls for a single provider.
3. **Use `09` (ReAct Prompting)** as a learning exercise to understand how agent reasoning works under the hood, or when working with older/custom open-source models that were not fine-tuned for native function calling.