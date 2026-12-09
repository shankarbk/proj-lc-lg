### Quick Cheat-Sheet: What LangChain Abstracts Away

| Step in the Loop | With LangChain (`07`) | Without LangChain / Raw Ollama (`08`) |
| --- | --- | --- |
| **Define a Tool** | `@tool` reads type hints & docstrings automatically | Write a nested JSON schema dictionary manually |
| **Switch Providers** | `init_chat_model(..., model_provider=...)` | Locked to `ollama.chat()` (different SDK needed for Gemini) |
| **Attach Tools** | `llm.bind_tools(tools)` | Pass `tools=tools_for_llm` into every chat call |
| **Chat History** | `SystemMessage`, `HumanMessage`, `ToolMessage` | Raw dicts: `{"role": "system" / "user" / "tool", "content": ...}` |
| **Read Tool Calls** | Standardized dict: `tool_call["name"]`, `tool_call["args"]` | SDK object attributes: `tool_call.function.name`, `.arguments` |
| **Run Tool** | `tool_to_use.invoke(tool_args)` (validates + traces) | `tool_to_use(**tool_args)` (direct Python function call) |
| **Read Final Text** | `ai_message.text` | `ai_message.content` |