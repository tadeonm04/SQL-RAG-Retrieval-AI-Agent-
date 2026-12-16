import os
import sqlite3
import re
from langchain_core.tools import tool
import chromadb
from chromadb.utils import embedding_functions

@tool
def get_database_schema() -> str:
    """Returns the detailed schema of the SQL database. Execute this always before writing a SQL query."""
    db_path = os.getenv('DB_PATH')
    try:
        if not db_path or not os.path.exists(db_path):
            return 'Error: Database not configured or invalid path.'
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;")
        tables = cursor.fetchall()
        conn.close()
        
        if not tables:
            return 'The database is empty (no tables found).'
        
        schema_text = '\n\n'.join([t[0] for t in tables])
        return f'Database Schema:\n\n{schema_text}'
    except Exception as e:
        return f'Error getting schema: {str(e)}'

@tool
def run_sql_query(sql_query: str) -> str:
    """Executes a SQL SELECT query against the database and returns tabular results."""
    db_path = os.getenv('DB_PATH')
    try:
        forbidden_pattern = re.compile(r'\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|GRANT|REVOKE)\b', re.IGNORECASE)
        if forbidden_pattern.search(sql_query):
            return 'Security Error: Only read queries (SELECT) are allowed.'

        if not db_path or not os.path.exists(db_path):
            return 'Error: Database not configured or invalid path.'

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        results = cursor.fetchall()
        
        cols = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()

        if not results:
            return 'Query executed successfully but returned no rows.'

        formatted_rows = [f'Columns: {cols}'] + [str(row) for row in results[:20]]
        return f'Query successful ({len(results)} rows returned):\n' + '\n'.join(formatted_rows)
    except Exception as e:
        return f'Error executing SQL: {str(e)}'

@tool
def search_knowledge_base(query: str, k: int = 4) -> str:
    """Performs semantic search on the unstructured knowledge base (PDF documents / RAG)."""
    db_path = os.getenv('CHROMA_DB_DIR')
    try:
        if not db_path or not os.path.exists(db_path):
            return 'Error: ChromaDB vector database not found at the specified path.'

        # Using the exact same native client and model as your ingestion script
        client = chromadb.PersistentClient(path=db_path)
        embedding_model = embedding_functions.DefaultEmbeddingFunction()
        
        collection = client.get_collection(
            name='unified_knowledge_base',
            embedding_function=embedding_model
        )
        
        results = collection.query(
            query_texts=[query],
            n_results=k
        )
        
        if not results['documents'] or not results['documents'][0]:
            return f"No relevant information found for the query: '{query}'."

        formatted_docs = []
        # results['documents'][0] contains the matched texts
        # results['metadatas'][0] contains the matched metadata dictionaries
        for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
            source = meta.get('source_document', 'Unknown')
            page = meta.get('page', 'N/A')
            formatted_docs.append(f"[{i}] Source: {source} (Page {page})\nContent: {doc}")

        return '\n\n'.join(formatted_docs)
    except Exception as e:
        return f'Error querying ChromaDB natively: {str(e)}'

available_tools = [get_database_schema, run_sql_query, search_knowledge_base]