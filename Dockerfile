FROM python:3.10-slim

WORKDIR /app

# Install system dependencies if required by some native python packages
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install the English language model for spaCy
RUN python -m spacy download en_core_web_sm

# Copy the rest of the application files
COPY . .

# Set PYTHONPATH so the src module can be found
ENV PYTHONPATH=/app

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# The CMD is overridden in docker-compose.yml depending on the service
