# Use an official lightweight Python image
FROM python:3.12-slim

# Prevent Python from writing .pyc files and force unbuffered console output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Configure data paths explicitly because .env is excluded by .dockerignore.
ENV DB_PATH=/app/nordichome.db
ENV CHROMA_DB_DIR=/app/chroma_db

# Working directory inside the container
WORKDIR /app

# Copy requirements first to take advantage of Docker layer caching
COPY requirements.txt .

# Install dependencies and the SQLite system library required by LangGraph and Chroma.
RUN apt-get update && \
    apt-get install -y --no-install-recommends sqlite3 libsqlite3-dev && \
    pip install --no-cache-dir -r requirements.txt && \
    apt-get purge -y libsqlite3-dev && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

# Copy the application code and local data.
COPY agent_graph.py streamlit_app.py prompt_agent.md tools.py ./
COPY chroma_db ./chroma_db
COPY nordichome.db ./



# Expose the default Streamlit and Cloud Run port
EXPOSE 8080

# Run the application. Streamlit must listen on port 8080 for Cloud Run.
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8080", "--server.address=0.0.0.0"]