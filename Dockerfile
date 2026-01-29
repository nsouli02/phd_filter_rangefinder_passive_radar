# Use Python 3.9 slim image as base
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies for matplotlib and other libraries
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    make \
    libblas-dev \
    liblapack-dev \
    gfortran \
    python3-tk \
    libx11-dev \
    libxext-dev \
    libxrender-dev \
    libxtst6 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all Python source files
COPY *.py ./

# Copy input data files (CSV files for trajectory data)
COPY *.csv ./

# Copy radar and range finder data files
COPY data_collected_radar*.txt ./
COPY rx2_range_values*.txt ./

# Note: data/ directory is mounted as a volume in docker-compose.yml
# so we don't need to copy it into the image
RUN mkdir -p /app/data

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV FOR_DISABLE_CONSOLE_CTRL_HANDLER=1
ENV MPLBACKEND=TkAgg
ENV OUTPUT_DIR=/app/output
ENV DISPLAY=${DISPLAY:-:0}

# Create output directory (will be mounted as volume in docker-compose)
RUN mkdir -p /app/output

# Default command: keep container open (can run simulation manually or override in docker-compose)
CMD ["sh", "-c", "tail -f /dev/null"]

