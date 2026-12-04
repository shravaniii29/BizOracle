"""BizOracle Analyst agent (CP 3.4, Agent v0.1).

One LangGraph agent that answers business questions using only the analytics tools (`analytics.tools`). The model
reads the question, chooses tool calls and writes prose; tool execution, answer verification and the fallback answer
are deterministic code. See docs/stage-3-agent.md.

Modules:
    llm      settings from the environment and the chat-model adapter (Groq)
    tools    tool schemas for the model, generated from analytics.tools; execution through call_tool
    verify   answer schema, citations, per-statement grounding, deterministic fallback and data notes
    prompts  the texts for the four model calls (intake, plan, act, compose)
    analyst  the LangGraph workflow, the Analyst conversation object and the command line
             (python -m agents.analyst "question")
    benchmark the benchmark runner and metrics over benchmark_questions.json (python -m agents.benchmark)
"""
