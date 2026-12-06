FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    libosmesa6-dev \
    libgl1 \
    libglib2.0-0 \
    libglfw3 \
    && rm -rf /var/lib/apt/lists/*

# Note: metaworld is intentionally NOT installed in the agent sandbox.
# It is installed only in the hidden verifier phase to act as the oracle.
RUN pip install --no-cache-dir \
    mujoco==3.3.0 \
    numpy==2.2.4 \
    pillow==11.1.0 \
    packaging==24.2 \
    pytest==8.4.1 \
    pytest-json-ctrf==0.3.5

ENV MUJOCO_GL=osmesa
WORKDIR /workspace

COPY workspace/ /workspace/
