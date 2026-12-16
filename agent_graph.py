import os
from typing import TypedDict, Annotated
from langchain_core.messages import SystemMessage, trim_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

#Local imports 
from tools import available_tools

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def load_system_prompt() -> str:
    '''Reads the prompt from the external markdown file.'''
    base_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(base_dir, 'prompt_agent.md')
    
    if not os.path.exists(prompt_path):
        return "You are a helpful AI assistant."
        
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()

def build_agent_graph(checkpointer):
    llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
    llm_with_tools = llm.bind_tools(available_tools)
    system_prompt = load_system_prompt()

    def call_model_node(state: AgentState):
        # 1. Trimming strategy: Forzar que el corte siempre inicie en un Humano
        trimmed_history = trim_messages(
            state['messages'],
            max_tokens=12, 
            strategy='last',
            token_counter=len,
            allow_partial=False,
            start_on='human'
        )

        # 2. Inject the absolute System Prompt before the trimmed context
        messages = [SystemMessage(content=system_prompt)] + trimmed_history
        
        response = llm_with_tools.invoke(messages)
        return {'messages': [response]}

    def route_tools(state: AgentState) -> str:
        last_msg = state['messages'][-1]
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return 'tools'
        return END

    workflow = StateGraph(AgentState)

    workflow.add_node('agent', call_model_node)
    workflow.add_node('tools', ToolNode(tools=available_tools))

    workflow.add_edge(START, 'agent')
    workflow.add_conditional_edges('agent', route_tools, {'tools': 'tools', END: END})
    workflow.add_edge('tools', 'agent')

    return workflow.compile(checkpointer=checkpointer)


"""
import os
from typing import TypedDict, Annotated
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import available_tools

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def load_system_prompt() -> str:
    '''Reads the prompt from the external markdown file.'''
    base_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(base_dir, 'prompt_agent.md')
    
    if not os.path.exists(prompt_path):
        return "ERROR: prompt not found. Please ensure 'prompt_agent.md' exists in the same directory as this script."
        
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()

def build_agent_graph(checkpointer):
    # Use a stable model that supports tools.
    llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite', temperature=0)
    llm_with_tools = llm.bind_tools(available_tools)

    # Inject the prompt dynamically into the LLM node.
    system_prompt = load_system_prompt()

    def call_model_node(state: AgentState):
        messages = [SystemMessage(content=system_prompt)] + state['messages']
        response = llm_with_tools.invoke(messages)
        return {'messages': [response]}

    def route_tools(state: AgentState) -> str:
        last_msg = state['messages'][-1]
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return 'tools'
        return END

    workflow = StateGraph(AgentState)

    workflow.add_node('agent', call_model_node)
    workflow.add_node('tools', ToolNode(tools=available_tools))

    workflow.add_edge(START, 'agent')
    workflow.add_conditional_edges('agent', route_tools, {'tools': 'tools', END: END})
    workflow.add_edge('tools', 'agent')

    return workflow.compile(checkpointer=checkpointer)
"""