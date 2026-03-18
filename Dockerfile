FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY proxy_server.py .

# Expose port
EXPOSE 8000

# Set environment variables
ENV PROXY_HOST=0.0.0.0
ENV PROXY_PORT=8000

# Run the application
CMD ["python", "proxy_server.py"]

