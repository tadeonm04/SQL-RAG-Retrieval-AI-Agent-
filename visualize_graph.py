import argparse
import os
from html import escape

from dotenv import load_dotenv
from IPython.display import HTML, Image, display
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

from agent_graph import build_agent_graph


def _in_notebook() -> bool:
    try:
        return get_ipython() is not None
    except NameError:
        return False


def _build_graph():
    return build_agent_graph(checkpointer=MemorySaver())


def render_graph_to_image(output_filename: str = 'agent_architecture.png') -> str:
    """Save the graph diagram and display it inline when running in Jupyter."""
    output_path = os.path.join(BASE_DIR, output_filename)
    graph = _build_graph()
    image_data = graph.get_graph().draw_mermaid_png()

    with open(output_path, 'wb') as image_file:
        image_file.write(image_data)

    print(f'Graph image saved to: {output_path}')
    if _in_notebook():
        display(Image(data=image_data))
    return output_path


def _flow_html(active_node: str, details: str) -> str:
    nodes = ('START', 'agent', 'tools', 'END')
    cards = []
    for node in nodes:
        active = ' active' if node == active_node else ''
        cards.append(f'<span class="node{active}">{escape(node)}</span>')
    detail_text = escape(details) or 'Esperando el siguiente evento...'
    return f"""<div style="font-family: sans-serif; padding: 12px 0;">
<style>
.flow {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.node {{ border: 1px solid #9ca3af; border-radius: 6px; padding: 8px 12px; background: #f8fafc; }}
.node.active {{ color: white; background: #087e75; border-color: #087e75; box-shadow: 0 0 0 3px #087e7533; }}
.arrow {{ color: #64748b; }}
.detail {{ margin-top: 10px; white-space: pre-wrap; overflow-wrap: anywhere; color: #334155; }}
</style>
<div class="flow">{cards[0]}<span class="arrow">→</span>{cards[1]}<span class="arrow">↔</span>{cards[2]}<span class="arrow">→</span>{cards[3]}</div>
<div class="detail">{detail_text}</div></div>"""


def animate_graph(question: str) -> None:
    """Run a real query and highlight each LangGraph node as it executes."""
    graph = _build_graph()
    panel = display(HTML(_flow_html('START', 'Iniciando consulta...')), display_id=True) if _in_notebook() else None
    config = {'configurable': {'thread_id': 'visualization-demo'}}

    for event in graph.stream(
        {'messages': [HumanMessage(content=question)]},
        config=config,
        stream_mode='updates',
    ):
        for node_name, update in event.items():
            messages = update.get('messages', [])
            latest_message = messages[-1] if messages else None
            tool_calls = getattr(latest_message, 'tool_calls', []) or []
            if tool_calls:
                details = 'El modelo solicita: ' + ', '.join(call['name'] for call in tool_calls)
            elif latest_message is not None:
                content = getattr(latest_message, 'content', '')
                details = str(content)[:600] or f'Evento completado en {node_name}.'
            else:
                details = f'Evento completado en {node_name}.'

            if panel:
                panel.update(HTML(_flow_html(node_name, details)))
            else:
                print(f'[{node_name}] {details}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Renderiza y recorre el grafo LangGraph.')
    parser.add_argument('--question', help='Ejecuta una consulta y muestra el recorrido por nodos.')
    args = parser.parse_args()

    try:
        render_graph_to_image()
        if args.question:
            animate_graph(args.question)
        else:
            print('Para animar una ejecucion: python visualize_graph.py --question "Tu consulta"')
    except Exception as error:
        raise SystemExit(f'No se pudo visualizar el grafo: {error}') from error


if __name__ == '__main__':
    main()