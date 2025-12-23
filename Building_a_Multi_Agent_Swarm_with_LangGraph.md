# Building a Multi-Agent Swarm with LangGraph: When AI Agents Work Together

*How to create intelligent agents that collaborate, hand off tasks, and leverage specialized tools*

---

Imagine a world where AI agents don't just work in isolation, but collaborate seamlessly—passing tasks to each other like a well-coordinated team. One agent excels at math, another at web research. When a question comes in, they automatically route it to the right specialist. This isn't science fiction; it's what we can build today with **LangGraph Swarm**.

In this tutorial, we'll build a minimal multi-agent system where two specialized agents work together, each equipped with different tools and the ability to hand off tasks when needed. By the end, you'll understand how to create collaborative AI systems that are more powerful than the sum of their parts.

## Why Multi-Agent Systems?

Traditional single-agent systems have limitations. They're like a jack-of-all-trades—competent at many things but not exceptional at any. Multi-agent systems, on the other hand, allow you to:

- **Specialize**: Each agent can be optimized for specific tasks
- **Scale**: Add new agents without rewriting existing ones
- **Collaborate**: Agents can hand off complex problems to the right specialist
- **Extend**: Easily add new capabilities by adding new agents

Our demo will feature two agents:
- **MathAgent**: A mathematical expert with a custom addition tool
- **SearchAgent**: A web research specialist using Tavily Search

## Setting Up the Environment

Before we dive into the code, let's set up our development environment. We'll need several libraries from the LangChain ecosystem.

```python
!pip install -U \
    langchain==0.3.27 \
    langgraph==0.6.4 \
    langchain-openai==0.3.28 \
    langchain-community==0.3.27 \
    langchain-tavily==0.2.11 \
    langgraph-swarm==0.0.14 \
    rich
```

The key library here is `langgraph-swarm`, which provides the multi-agent collaboration framework. We're also using `rich` for beautiful terminal output, making our agent interactions easier to read.

## Configuring API Keys

Our system needs two API keys:

1. **OpenAI API Key**: For the language model (we'll use GPT-4o-mini)
2. **Tavily API Key**: For web search capabilities

You can get your Tavily API key from [https://www.tavily.com/](https://www.tavily.com/) (they offer a free tier).

```python
import os

# OpenAI Configuration
os.environ['AZURE_OPENAI_API_KEY'] = "your-api-key-here"
os.environ['AZURE_OPENAI_ENDPOINT'] = "your-endpoint-here"
os.environ['OPENAI_API_VERSION'] = "2023-05-15"

# Tavily Configuration
os.environ["TAVILY_API_KEY"] = "your-tavily-key-here"
```

**Security Note**: In production, never hardcode API keys. Use environment variables or a secrets management service.

## Importing the Building Blocks

Now let's import the essential components for our multi-agent system:

```python
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_handoff_tool, create_swarm
from langgraph.checkpoint.memory import InMemorySaver
```

Here's what each import does:

- **`tool`**: Decorator that converts Python functions into agent-callable tools
- **`AzureChatOpenAI`**: Wrapper for OpenAI's language models via Azure
- **`create_react_agent`**: Creates an agent with ReAct (Reasoning + Acting) capabilities
- **`create_handoff_tool`**: Enables agents to transfer control to other agents
- **`create_swarm`**: Orchestrates multiple agents into a collaborative system
- **`InMemorySaver`**: Provides conversation memory across agent handoffs

## Adding Web Search Capabilities

Our SearchAgent needs the ability to search the web. We'll use Tavily Search, which provides real-time web search capabilities:

```python
from langchain_tavily import TavilySearch

web_search_tool = TavilySearch(max_results=1)
```

Setting `max_results=1` keeps responses concise. You can increase this if you need more comprehensive search results.

## Initializing the Language Model

We'll use GPT-4o-mini for our agents. It's cost-effective, fast, and supports both custom and prebuilt tools:

```python
model = AzureChatOpenAI(
    azure_deployment="gpt-4o-mini",
    model="gpt-4o-mini",
    temperature=0.7
)
```

The `temperature=0.7` setting balances creativity with reliability—perfect for our collaborative agents.

## Creating a Custom Tool

One of the powerful features of LangGraph is the ability to create custom tools. Let's create a simple addition tool for our MathAgent:

```python
@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b
```

The `@tool` decorator is crucial here. It tells LangGraph that this function should be available to agents as a callable tool. The docstring becomes the tool's description, helping the agent understand when to use it.

## Building Our Specialized Agents

Now comes the exciting part—creating our two specialized agents. Each agent has:
- A specific set of tools
- A handoff tool to transfer control
- A custom prompt defining its role

### MathAgent: The Mathematical Expert

```python
math_agent = create_react_agent(
    model=model,
    tools=[
        add,
        create_handoff_tool(
            agent_name="SearchAgent", 
            description="Transfer to SearchAgent for internet help"
        )
    ],
    prompt="You are MathAgent, a helpful assistant who is great at math problems. If a question needs external information, hand it over to SearchAgent.",
    name="MathAgent",
)
```

MathAgent has access to our custom `add` tool and can hand off to SearchAgent when questions require external information.

### SearchAgent: The Web Research Specialist

```python
search_agent = create_react_agent(
    model=model,
    tools=[
        web_search_tool,
        create_handoff_tool(
            agent_name="MathAgent", 
            description="Transfer to MathAgent for math help"
        )
    ],
    prompt="You are SearchAgent, a helpful assistant who uses the internet to answer questions. If a user needs math help, transfer them to MathAgent.",
    name="SearchAgent",
)
```

SearchAgent uses Tavily Search for web queries and can hand off mathematical problems to MathAgent.

## Adding Memory to the System

For agents to maintain context across handoffs, we need a memory system:

```python
checkpointer = InMemorySaver()
```

`InMemorySaver` provides short-term memory during the session, allowing agents to remember previous messages even after handoffs.

## Creating the Swarm

Now we bring our agents together into a collaborative swarm:

```python
workflow = create_swarm(
    agents=[math_agent, search_agent],
    default_active_agent="MathAgent"
)
```

The `default_active_agent` parameter determines which agent handles the first message. In our case, MathAgent is the default entry point.

## Compiling the Application

Before we can use our swarm, we need to compile it with our memory system:

```python
app = workflow.compile(checkpointer=checkpointer)
```

Think of this as "activating" our multi-agent system. The compiled app is ready to handle conversations.

## Setting Up Conversation Threads

Each conversation needs a unique thread ID to track message history:

```python
config = {"configurable": {"thread_id": "1"}}
```

In a production system, you'd generate unique thread IDs for each user session.

## Testing the System

Let's see our agents in action! We'll test two scenarios:

### Test 1: Web Search Query (Agent Handoff)

First, let's ask a question that requires web search, which should trigger a handoff from MathAgent to SearchAgent:

```python
turn_1 = app.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in Edinburgh today?"}]},
    config
)
```

What happens here is fascinating:
1. MathAgent receives the question
2. It recognizes this needs external information
3. It uses the handoff tool to transfer to SearchAgent
4. SearchAgent uses Tavily Search to find the answer
5. SearchAgent responds with the current weather

Let's make the output prettier using the Rich library:

```python
from rich import print
from rich.markdown import Markdown

# Extract agent's response
first_response = turn_1["messages"][-1]
content = first_response.content

text = content.strip()
markdown = Markdown(text)

# Print with rich formatting
print("[bold green] 🌤️ Agent's Response:[/bold green]\n")
print(markdown)
```

### Test 2: Math Question (No Handoff)

Now let's test a math question that MathAgent should handle directly:

```python
turn_2 = app.invoke(
    {"messages": [{"role": "user", "content": "What's 42 + 58?"}]},
    config
)

second_response = turn_2["messages"][-1]
print("Agent:", second_response.content)
```

In this case, MathAgent recognizes it can solve this directly using its `add` tool, so no handoff occurs.

## Understanding the Magic

What makes this system powerful is the **automatic routing**. The agents decide when to hand off based on:
- The nature of the question
- Their available tools
- Their role descriptions

You don't need to write complex routing logic—the agents figure it out themselves using their language understanding capabilities.

## Key Takeaways

1. **Specialization Works**: Each agent excels at its domain, making the system more reliable
2. **Handoffs Are Seamless**: Agents automatically route questions to the right specialist
3. **Easy to Extend**: Adding a new agent is as simple as creating it and adding it to the swarm
4. **Tools Are Powerful**: Custom tools let you add any functionality your agents need

## What's Next?

This is just the beginning. You can extend this system by:

- **Adding More Agents**: Create agents for different domains (coding, writing, analysis)
- **More Sophisticated Tools**: Add database queries, API integrations, or file operations
- **Persistent Memory**: Replace `InMemorySaver` with a database-backed checkpoint system
- **Error Handling**: Add retry logic and error recovery mechanisms
- **Monitoring**: Track agent performance, handoff patterns, and tool usage

## Conclusion

Multi-agent systems represent the next evolution in AI applications. By combining specialized agents with intelligent handoff mechanisms, we can build systems that are more capable, more reliable, and easier to maintain than monolithic single-agent systems.

The LangGraph Swarm framework makes this accessible—you don't need to be an AI researcher to build sophisticated multi-agent systems. With just a few lines of code, you can create agents that collaborate, specialize, and solve problems together.

The future of AI isn't one super-intelligent agent—it's teams of specialized agents working together, each bringing their unique strengths to solve complex problems.

---

*Ready to build your own multi-agent system? Start with this code, experiment with different agents and tools, and see what collaborative AI can do for your use case.*

