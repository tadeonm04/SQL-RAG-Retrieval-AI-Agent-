import argparse
import json
import os
import sqlite3
import textwrap
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'agent_audit_history.sqlite')


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        blocks = [block.get('text', '') for block in content if isinstance(block, dict)]
        return '\n'.join(text for text in blocks if text)
    return json.dumps(content, ensure_ascii=False, default=str)


def _message_to_dict(message: Any, timestamp: str | None = None) -> dict[str, Any]:
    message_type = type(message).__name__
    role = {
        'HumanMessage': 'human',
        'AIMessage': 'assistant',
        'ToolMessage': 'tool',
        'SystemMessage': 'system',
    }.get(message_type, message_type)
    result = {
        'role': role,
        'type': message_type,
        'id': getattr(message, 'id', None),
        'content': getattr(message, 'content', None),
        'timestamp': timestamp,
    }
    for attribute in ('name', 'tool_calls', 'invalid_tool_calls', 'usage_metadata', 'response_metadata'):
        value = getattr(message, attribute, None)
        if value:
            result[attribute] = value
    return result


def _message_key(message: Any) -> str:
    message_id = getattr(message, 'id', None)
    if message_id:
        return message_id
    return json.dumps(_message_to_dict(message), sort_keys=True, default=str)


def list_threads(saver: SqliteSaver) -> list[dict[str, Any]]:
    rows = saver.conn.execute(
        'SELECT thread_id, COUNT(*) AS checkpoints, MAX(checkpoint_id) AS latest '
        'FROM checkpoints GROUP BY thread_id ORDER BY latest DESC'
    ).fetchall()
    return [
        {'thread_id': thread_id, 'checkpoints': checkpoints, 'latest_checkpoint': latest}
        for thread_id, checkpoints, latest in rows
    ]


def read_session(saver: SqliteSaver, thread_id: str, limit: int | None = None) -> dict[str, Any]:
    config = {'configurable': {'thread_id': thread_id}}
    snapshots = list(saver.list(config, limit=limit))
    snapshots.reverse()

    result = {'thread_id': thread_id, 'snapshots': [], 'messages': []}
    seen_messages: set[str] = set()

    for snapshot in snapshots:
        checkpoint = snapshot.checkpoint
        channel_values = checkpoint.get('channel_values', {})
        messages = channel_values.get('messages', [])
        snapshot_data = {
            'checkpoint_id': checkpoint.get('id'),
            'parent_checkpoint_id': checkpoint.get('parent_checkpoint_id'),
            'metadata': snapshot.metadata,
            'new_messages': [],
        }
        for message in messages:
            key = _message_key(message)
            if key not in seen_messages:
                seen_messages.add(key)
                message_data = _message_to_dict(message, checkpoint.get('ts'))
                snapshot_data['new_messages'].append(message_data)
                result['messages'].append(message_data)
        result['snapshots'].append(snapshot_data)

    return result


def print_threads(threads: list[dict[str, Any]]) -> None:
    if not threads:
        print(f'No hay sesiones en {DB_PATH}')
        return
    print(f'Sesiones disponibles en {DB_PATH}:')
    for item in threads:
        print(f"- {item['thread_id']} ({item['checkpoints']} checkpoints)")


def print_session(session: dict[str, Any]) -> None:
    print(f"--- Auditoría: {session['thread_id']} ---")
    if not session['messages']:
        print('La sesión no contiene mensajes.')
        return
    for index, message in enumerate(session['messages'], start=1):
        content = _content_to_text(message.get('content'))
        print(f"\n[{index}] {message['type']}")
        print(content if len(content) <= 1000 else content[:1000] + '\n... [truncado]')
        if message.get('tool_calls'):
            print(f"Tool calls: {[call.get('name') for call in message['tool_calls']]}")
        if message.get('usage_metadata'):
            print(f"Tokens: {message['usage_metadata']}")


def print_recent_table(session: dict[str, Any], count: int) -> None:
    messages = session['messages'][-count:]
    if not messages:
        print('La sesión no contiene mensajes.')
        return

    rows = []
    for message in messages:
        value = _content_to_text(message.get('content')).replace('\n', ' ')
        rows.append((message.get('timestamp') or 'N/D', message['role'], value))

    widths = (25, 10, 100)
    header = ('timestamp', 'role', 'value')
    separator = '-+-'.join('-' * width for width in widths)
    print(f"--- Últimos {len(rows)} mensajes: {session['thread_id']} ---")
    print(' | '.join(value.ljust(width) for value, width in zip(header, widths)))
    print(separator)
    for timestamp, role, value in rows:
        wrapped = textwrap.wrap(value, width=widths[2]) or ['']
        print(' | '.join((timestamp, role, wrapped[0]) [index].ljust(widths[index]) for index in range(3)))
        for line in wrapped[1:]:
            print(' | '.join(('', '', line)[index].ljust(widths[index]) for index in range(3)))


def main() -> None:
    parser = argparse.ArgumentParser(description='Audita agent_audit_history.sqlite sin ejecutar el modelo.')
    parser.add_argument('--thread-id', help='Sesión concreta que se desea leer.')
    parser.add_argument('--all', action='store_true', help='Exporta todas las sesiones.')
    parser.add_argument('--json', action='store_true', help='Devuelve la auditoría en JSON estructurado.')
    parser.add_argument('--table', action='store_true', help='Muestra una tabla con los mensajes más recientes.')
    parser.add_argument('--last', type=int, default=5, help='Cantidad de mensajes de la tabla (por defecto: 5).')
    parser.add_argument('--limit', type=int, help='Limita los checkpoints leídos por sesión.')
    args = parser.parse_args()

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f'No existe la base de auditoría: {DB_PATH}')

    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        saver = SqliteSaver(conn)
        threads = list_threads(saver)
        if args.thread_id:
            sessions = [read_session(saver, args.thread_id, args.limit)]
        elif args.all:
            sessions = [read_session(saver, item['thread_id'], args.limit) for item in threads]
        elif args.json:
            print(json.dumps({'database': DB_PATH, 'sessions': threads}, ensure_ascii=False, indent=2))
            return
        else:
            print_threads(threads)
            sessions = [read_session(saver, item['thread_id'], args.limit) for item in threads]
            args.table = True

        if args.json:
            print(json.dumps({'database': DB_PATH, 'sessions': sessions}, ensure_ascii=False, indent=2, default=str))
        elif args.table:
            for session in sessions:
                print_recent_table(session, args.last)
        else:
            for session in sessions:
                print_session(session)


if __name__ == '__main__':
    main()