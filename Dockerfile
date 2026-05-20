FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed by some ML packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi uvicorn python-multipart

# Copy application source
COPY . .

# Expose API port
EXPOSE 8000

# API keys are injected at runtime via environment variables — never bake them in.
# For AWS ECS: set in Task Definition → Container → Environment Variables.
# For local Docker: use docker-compose.yml (reads from .env file).
ENV COHERE_API_KEY=""
ENV GROQ_API_KEY=""
ENV QDRANT_URL=""
ENV QDRANT_API_KEY=""

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
