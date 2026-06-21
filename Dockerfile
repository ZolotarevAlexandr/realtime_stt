FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Copy dependency files first to leverage caching
COPY pyproject.toml .
# We will copy uv.lock if it exists, otherwise just pyproject.toml
# Since we might not have a uv.lock locally yet, we do a trick: copy pyproject.toml and conditionally uv.lock
COPY pyproject.toml uv.lock* ./

# Install dependencies using uv sync (it will create uv.lock if it doesn't exist)
RUN UV_HTTP_TIMEOUT=120; uv sync --no-dev

# Copy source code
COPY . .

# Expose port
EXPOSE 8765

# Run the application
CMD ["uv", "run", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8765"]
