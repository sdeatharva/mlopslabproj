# Base image: Python 3.12 slim as required by Handbook Section 9
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Step 1: Copy ONLY requirements.txt and install dependencies
# (Must come BEFORE copying code for Docker layer caching - marked item)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 2: Copy application code, package source, and champion model
COPY app/ app/
COPY src/ src/
COPY models/ models/
COPY params.yaml .

# Expose container port as specified in PROBLEM.md Section 6
EXPOSE 8000

# Start Uvicorn bound to 0.0.0.0 and port 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]