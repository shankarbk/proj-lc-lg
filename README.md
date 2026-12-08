## Repo info :
Here LLM Decided (NOt agent) which tool needs to be called on which input.
- The reasoning engine decides which tool to call with which arguments.
- The agent execution runtime which actually runs those tool.

- we used tavily cllient - to search whether over internet via tool

1. what each import section describes ?
2. what is prompt format ?
3. what is prompt template ?
4. why we use prompt template instead of f string python ?
5. what is runnable interface ? understand the flow with example. (pipe operator)


## Langsmith 
LangSmith is a framework-agnostic platform created by the team behind LangChain for observing, testing, debugging, deploying, and evaluating Large Language Model (LLM) applications and AI agents.

Core Purpose & Key Functions : 
- Tracing & Debugging
- Evaluation & Testing
- Production Monitoring
- Deployment & Governance

Common Usage Examples:
- Debugging a RAG or agent workflow
- Testing prompt or model upgrades
- Monitoring live support or internal agents

- Loin to get Free API key - https://smith.langchain.com/

## What does the pipe operator | represent in the code chain = summary_prompt_template | llm? 
- LCEL chaining syntax that connects components in a pipeline
- It creates a reusable, composable pipeline with automatic data flow and error handling
[ LCEL syntax creates a unified, reusable chain that handles data flow between components automatically. 
  This makes the code more maintainable, allows for easy composition of complex pipelines, provides built-in error handling, and enables advanced   features like streaming and parallel execution. 
  You can reuse the chain multiple times with different inputs without manually managing the data flow between prompt and LLM. ]

- LCEL syntax creates a unified, reusable chain that handles data flow between components automatically. This makes the code more maintainable, allows for easy composition of complex pipelines, provides built-in error handling, and enables advanced   features like streaming and parallel execution. You can reuse the chain multiple times with different inputs without manually managing the data flow between prompt and LLM.

## What happens when you call chain.invoke(input={"information": information})?
- It executes the entire chain: formats the prompt with the input, then sends it to the LLM
[   Explanation: The invoke() method executes the entire LCEL chain. First, it passes the input dictionary to the PromptTemplate, which formats the template by substituting {information} with the provided value. Then, the formatted prompt is automatically passed to the   ChatOpenAI LLM, which generates and returns the response.]

## what is the purpose of input_variables=["information"]

 - It specifies which variables in the template string need to be filled with actual values
 [ The input_variables parameter tells the PromptTemplate which placeholders in the template string (like {information}) need to be replaced with actual values when the template is used. This ensures the template knows what inputs to expect and validates   that all required variables are provided. ]
 =============================

## what is react agent architecture ?
ReAct (Reasoning + Acting) is an AI agent architecture that combines step-by-step reasoning with external tool in a continuous loop until a task is solved

- Introduced in a 2022 research paper by Princeton and Google researchers, it solves a major flaw in standard Large Language Models (LLMs): instead of guessing an answer in one shot, the agent pauses to think, checks real-world data via tools, and adjusts its plan based on what it finds.

## what is react agent
A ReAct agent (short for Reasoning and Acting) is an AI framework that enables a Large Language Model (LLM) to solve complex tasks by alternating between internal step-by-step reasoning and taking external actions

Instead of answering a prompt in a single pass using only its pre-trained knowledge, a ReAct agent operates in an iterative loop until it reaches a verified conclusion.

## uv add langchain-tavily 
langchain-tavily is the official Python integration package that connects the Tavily AI search and web-data APIs with the LangChain framework. 

- Its main purpose is to give Large Language Models (LLMs) and AI agents real-time, LLM-ready web access so they can look up current information, read web pages, and explore websites without you having to build custom scrapers or search parsers.

- Loin to get Free API key  - https://app.tavily.com/

## what is tavily-python and its purpose

tavily-python is the official Python SDK for Tavily, a search and web extraction API built specifically for AI agents and Retrieval-Augmented Generation (RAG) applications.
Its main purpose is to connect Large Language Models (LLMs) to real-time, accurate web data—solving the issue of outdated training data and reducing AI hallucinations—without requiring developers to build custom web scrapers or parse raw HTML.