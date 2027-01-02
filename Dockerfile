# syntax=docker/dockerfile:1

FROM python:3.14-slim AS builder-base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
        binutils \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3

WORKDIR /app


# ------------------------------------------------------------------------------
# Builder: Core CLI only (no PyVista, VTK, or Trame UI)
# ------------------------------------------------------------------------------
FROM builder-base AS builder-core

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY kanam ./kanam

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable \
    && rm -f /app/.venv/bin/kanam-ui \
    && find /app/.venv -type f -name '*.so*' -exec strip --strip-unneeded {} + 2>/dev/null || true \
    && find /app/.venv/lib -type d -name tests -prune -exec rm -rf {} + \
    && find /app/.venv/lib -type f \( -name '*.pyi' -o -name '*.a' \) -delete \
    && rm -rf /app/.venv/lib/python*/site-packages/matplotlib/mpl-data/sample_data


# ------------------------------------------------------------------------------
# Builder: Full CLI + 3D PyVista + Trame Web Studio
# ------------------------------------------------------------------------------
FROM builder-base AS builder-ui

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --extra ui --no-install-project

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY kanam ./kanam

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ui --no-editable \
    && find /app/.venv -type f -name '*.so*' -exec strip --strip-unneeded {} + 2>/dev/null || true \
    && find /app/.venv/lib -type d -name tests -prune -exec rm -rf {} + \
    && find /app/.venv/lib -type f \( -name '*.pyi' -o -name '*.a' \) -delete \
    && rm -rf \
        /app/.venv/lib/python*/site-packages/matplotlib/mpl-data/sample_data \
        /app/.venv/lib/python*/site-packages/trame_vuetify/module/v2-serve \
        /app/.venv/lib/python*/site-packages/trame_vuetify/module/v3-lab-serve \
        /app/.venv/lib/python*/site-packages/trame_vuetify/module/v4-serve \
        /app/.venv/lib/python*/site-packages/trame_vuetify/module/v4-lab-serve


# ------------------------------------------------------------------------------
# Runtime Base (shared non-root user, workspace, entrypoint)
# ------------------------------------------------------------------------------
FROM python:3.14-slim AS runtime-base

RUN groupadd --system kanam \
    && useradd --system --gid kanam --create-home --home-dir /home/kanam kanam \
    && mkdir -p /workspace \
    && chown -R kanam:kanam /home/kanam /workspace

COPY --chmod=0755 scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/.cache \
    KANAM_DOCKER=1


# ------------------------------------------------------------------------------
# Target: core (lightweight CLI-only image)
#   docker build --target core -t kanam-core .
# ------------------------------------------------------------------------------
FROM runtime-base AS core

COPY --from=builder-core --chown=kanam:kanam /app/.venv /app/.venv

USER kanam
WORKDIR /workspace

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["kanam", "--help"]


# ------------------------------------------------------------------------------
# Target: ui (default full image with CLI + 3D PyVista + Trame Web Studio)
#   docker build -t kanam .
# ------------------------------------------------------------------------------
FROM runtime-base AS ui

# Minimal Mesa/EGL/X11 shared libraries for headless VTK/PyVista & Matplotlib rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 \
        libegl-mesa0 \
        libgl1 \
        libgl1-mesa-dri \
        libgomp1 \
        libx11-6 \
        libxcursor1 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-ui --chown=kanam:kanam /app/.venv /app/.venv

ENV PYVISTA_OFF_SCREEN=true \
    VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow \
    TRAME_SERVER=1 \
    TRAME_DEFAULT_HOST=0.0.0.0

USER kanam
WORKDIR /workspace

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import pathlib, re, sys, urllib.request; cmd = pathlib.Path('/proc/1/cmdline').read_bytes().replace(b'\\x00', b' ').decode(errors='ignore'); sys.exit(0) if 'kanam-ui' not in cmd else None; mp = re.search(r'(?:--port|-p)(?:=|\\s+)(\\d+)', cmd); port = mp.group(1) if mp else '8080'; mh = re.search(r'--host(?:=|\\s+)(\\S+)', cmd); h = mh.group(1) if mh else '127.0.0.1'; host = '127.0.0.1' if h in ('0.0.0.0', '::', '') else h; urllib.request.urlopen(f'http://{host}:{port}/', timeout=3)"]

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["kanam-ui", "--server", "--host", "0.0.0.0", "--port", "8080", "--timeout", "0"]
