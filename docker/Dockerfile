FROM python:3.13-slim

ARG FLB_UID=1000

ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONUNBUFFERED=1
ENV FLB_DATA_DIR=/data
ENV FLWR_HOME=/data/flwr

# minimal software stack
RUN apt-get update && \
    apt-get install -y --no-install-recommends openssl sqlite3 libsqlite3-dev nano && \
    apt-get clean

# set up the flb user
# give rw access to /data and /certs, and only r to /app
RUN useradd --create-home --uid "${FLB_UID}" flb && \
    mkdir -p /app /data /certs && \
    chown flb:flb /data /certs

# set the working directory
WORKDIR /app

# move and install dependencies first
COPY pyproject.toml README.md LICENSE ./
COPY src/flbench/__init__.py src/flbench/__meta__.py src/flbench/
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu .

# copy and install FLBench itself
COPY src src
COPY env.sh ./
RUN pip install --no-deps -e .

# switch user
USER flb

# source the environment setup before running any command
ENTRYPOINT ["/bin/bash", "-c", "source /app/env.sh && exec \"$@\"", "--"]
CMD ["/bin/bash"]
