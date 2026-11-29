FROM ghcr.io/osgeo/gdal:ubuntu-full-3.13.3

# Compilers and headers for packages built from source against the image's
# GDAL (rasterio, fiona); git for git+ requirements
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    git \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.4 /uv /usr/local/bin/uv

# Install into the image's Python, alongside its GDAL bindings
ENV UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

COPY requirements.txt /tmp/requirements.txt
# Build rasterio against the image's GDAL rather than using its bundled copy
RUN uv pip install --no-binary rasterio -r /tmp/requirements.txt

COPY . /code

WORKDIR /code

# Provenance, recorded in output STAC Items by dep_tools (processing extension).
# Supplied at build time: --build-arg DOCKER_IMAGE=<image:tag> --build-arg COMMIT=<sha>
ARG DOCKER_IMAGE
ARG COMMIT
ENV IMAGE_TAG=$DOCKER_IMAGE
ENV COMMIT=$COMMIT
ENV IMAGE_REPO=https://github.com/digitalearthpacific/dep-geomad/tree/$COMMIT/
