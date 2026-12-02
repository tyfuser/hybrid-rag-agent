FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir pytest

ENV PYTHONPATH=src

CMD ["sh", "-c", "python -m pytest -v && python -m hybrid_rag_agent.eval"]
