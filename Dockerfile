# Base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY app.py .
COPY mlruns/ mlruns/

# Expose Flask port
EXPOSE 5000

# Command to run the API
CMD ["python", "app.py"]
