# Use official TensorFlow runtime as base (GPU version)
FROM tensorflow/tensorflow:2.11.0-gpu

# Set working directory
WORKDIR /app

# Copy project files
COPY requirements.txt .
COPY src/ ./src/
COPY docs/ ./docs/

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port for API (if we wrap with FastAPI later)
EXPOSE 8000

# Default command: training script
CMD ["python", "src/train.py"]
