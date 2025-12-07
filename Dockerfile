# Base image with Python 3.10 runtime
FROM python:3.10-slim

# Install system dependencies required for OCR and PDF handling
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libtesseract-dev \
        poppler-utils \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside the container
WORKDIR /app

# Copy dependency specification first to leverage Docker layer caching
COPY requirements.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project into the container image
COPY . .

# Provide a default command that prints available entry points
CMD ["python", "-m", "evaluation.compute_metrics", "--help"]
