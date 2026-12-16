import os
import sqlite3
import streamlit as st
import uuid
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from agent_graph import build_agent_graph

# --- Initial configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, '.env')
DB_PATH = os.path.join(BASE_DIR, 'agent_audit_history.sqlite')
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

st.set_page_config(page_title="OctaELPH", page_icon="⚙️")
st.title("SQL + RAG Assistant")

# --- Session and checkpointer management ---
# 1. Generate a unique UUID for each user when the page loads.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# 2. Store UI messages in Streamlit session state.
# (Keep them separate from the LangGraph database for fast rendering.)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Render the existing history on screen.
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Interaction logic ---
user_input = st.chat_input("Type your question...")

if user_input:
    # Display the user's question.
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Display a processing state.
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Analyzing data...")

        try:
            # Connect to the local LangGraph checkpointer.
            with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
                checkpointer = SqliteSaver(conn)
                checkpointer.setup()
                app = build_agent_graph(checkpointer)

                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                final_text = ""

                # Run the graph.
                for event in app.stream({"messages": [HumanMessage(content=user_input)]}, config=config):
                    for node, value in event.items():
                        last_msg = value["messages"][-1]

                        # Extract text from structured Gemini response.
                        if hasattr(last_msg, "content") and last_msg.content:
                            content = last_msg.content
                            if isinstance(content, list):
                                text_blocks = [blk["text"] for blk in content if isinstance(blk, dict) and "text" in blk]
                                chunk_text = "\n".join(text_blocks)
                            else:
                                chunk_text = str(content)

                            # Show only the final LLM result, not raw tool output.
                            if node == "agent":
                                final_text = chunk_text
                                message_placeholder.markdown(final_text)

            # Save final response to UI history.
            st.session_state.chat_history.append({"role": "assistant", "content": final_text})

        except Exception as e:
            error_msg = f"Execution error: {str(e)}"
            message_placeholder.markdown(error_msg)
            st.session_state.chat_history.append({"role": "assistant", "content": error_msg})