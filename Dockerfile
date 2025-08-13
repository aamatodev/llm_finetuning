# ───────────────────────── Base image ─────────────────────────
FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04
LABEL maintainer="Alessandro Amato"

ARG WANDB_API_KEY
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DISABLE_REQUIRE=true \
    WANDB_API_KEY=${WANDB_API_KEY} \
    PYTHONPATH=/workspace

RUN apt-get update && \
    apt-get install -y \
        git python3-pip python3-opencv python3-opengl \
        libsm6 libxext6 xvfb vim && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip

WORKDIR /workspace
VOLUME ["/workspace/output"]

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt &&

COPY . .

# editable installs (single layer keeps image smaller)
RUN pip install --no-cache-dir \
        -e ./external/trl

RUN pip install --no-cache-dir -e ./trl

# ─────────────────── Default process = interactive bash ───────
CMD ["bash"]
