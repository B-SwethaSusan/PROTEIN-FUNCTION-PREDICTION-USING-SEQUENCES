FROM python:3.11-slim

WORKDIR /app

# System deps for biopython / obonet / torch
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY config/ config/
COPY src/ src/
COPY app/ app/

# Copy model artefacts (production if available, else demo)
COPY models/ models/
COPY data/processed/ data/processed/
COPY data/raw/go.obo data/raw/

# Env vars — override if using production model
# The server auto-detects production/ paths if they exist
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
