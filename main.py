import os
import sqlite3
import datetime 
from dotenv import load_dotenv

# 1. Load the environment file from the absolute project directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, '.env')

if not os.path.exists(ENV_PATH):
    raise FileNotFoundError(f"CRITICAL: .env file not found at {ENV_PATH}")

load_dotenv(ENV_PATH)

# Import after loading the environment.
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from agent_graph import build_agent_graph

def run_cli():
    print('=' * 60)
    print('LangGraph Agent (SQL + RAG) | v1.0 | LOCAL')
    print("Type your question and press ENTER. Type 'exit' to finish.")
    print('=' * 60)

    # 2. Configure persistence.
    session_id = f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"[SYSTEM] Session ID: {session_id}\n")
    config = {'configurable': {'thread_id': session_id}}
    db_path = os.path.join(BASE_DIR, 'agent_audit_history.sqlite')
    
    # 3. Use a context manager to avoid database locking issues.
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()
        
        app = build_agent_graph(checkpointer)

        while True:
            try:
                user_input = input('\nUser: ').strip()

                if not user_input:
                    continue

                if user_input.lower() in ['exit', 'quit']:
                    print('Session finished!')
                    break

                print('\n--- PROCESSING ---')

                # app.stream orchestrates the graph, model, and tool execution.
                for event in app.stream({'messages': [HumanMessage(content=user_input)]}, config=config):
                    for node, value in event.items():
                        last_msg = value['messages'][-1]
                        if hasattr(last_msg, 'content') and last_msg.content:
                            print(f'[{node.upper()}]: {last_msg.content}***')

            except (KeyboardInterrupt, EOFError):
                print('\nSession safely finished (SQLite connection released)!')
                break
            except Exception as e:
                print(f'\nExecution error: {e}')

if __name__ == '__main__':
    run_cli()