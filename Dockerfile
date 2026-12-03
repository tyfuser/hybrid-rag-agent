FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -e ".[dev]"

EXPOSE 8081

CMD ["python", "-m", "hybrid_rag_agent.server", "--host", "0.0.0.0", "--port", "8081"]
