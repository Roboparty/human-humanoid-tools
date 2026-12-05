# Linux amd64 build floor: use Jammy for all build and packaging steps.
FROM ghcr.io/astral-sh/uv:0.12.9-python3.12-trixie-slim AS uv_dist
FROM ubuntu:22.04
COPY --from=uv_dist /usr/local/bin/uv /usr/local/bin/uv
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl xz-utils build-essential git fakeroot file libarchive-tools \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSLo /tmp/node.tar.xz https://nodejs.org/dist/v24.20.0/node-v24.20.0-linux-x64.tar.xz \
    && echo '2f2c0da162318f0de47665410c7c8c2ed3d36c8f3105de4bbc61176c70a7cbf2  /tmp/node.tar.xz' | sha256sum -c - \
    && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 && rm /tmp/node.tar.xz
ENV UV_PYTHON=3.12
RUN uv python install 3.12.14 --install-dir /opt/build-python
ENV UV_PYTHON_INSTALL_DIR=/opt/build-python
WORKDIR /work
