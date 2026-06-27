# Use lightweight python base image
FROM python:3.9-slim

# Install system dependencies needed for python packages and health check (curl)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /app

# Copy requirements file first to leverage docker caching
COPY requirements.txt .

# Install CPU version of PyTorch to minimize image size and other requirements
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy all source files into the container
COPY . .

# Ensure verification, models, and snapshots directories are created
RUN mkdir -p verification models snapshots logs

# Expose Streamlit's default port
EXPOSE 8501

# Copy and set permission on the entrypoint script
RUN chmod +x entrypoint.sh

# Use entrypoint script to launch the app
ENTRYPOINT ["./entrypoint.sh"]
