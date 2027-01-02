#!/usr/bin/env bash
# ==============================================================================
# Kanam Docker Runner
# ==============================================================================
# Runs Kanam inside Docker (UI web studio or CLI) and builds the local image
# automatically from the repository Dockerfile if it does not already exist.
#
# Usage:
#   bash scripts/kanam-docker.sh [OPTIONS] [--] [COMMAND_ARGS...]
#
# Options:
#   --ui                 Use the full UI + 3D PyVista image (kanam:latest, default)
#   --core               Use the lightweight CLI-only image (kanam-core:latest)
#   -i, --image IMAGE    Override Docker image tag (default depends on --ui/--core)
#   -H, --host HOST      Host interface to bind in UI mode (e.g. 127.0.0.1)
#   -p, --port PORT      Host port mapped to container port 8080 in UI mode (default: 8080)
#   -w, --workspace DIR  Host directory mounted to /workspace (default: $PWD)
#   --build              Force rebuild of the Docker image before running
#   --no-user-remap      Do not pass --user $(id -u):$(id -g) on Linux
#   --dry-run            Print the docker commands without executing them
#   -h, --help           Show this help message and exit
#
# Examples:
#   # Launch the web studio at http://localhost:8080 (auto-builds kanam:latest if missing)
#   bash scripts/kanam-docker.sh
#
#   # Run lightweight 2D/3D CLI generation using kanam-core:latest (data/2D exports)
#   bash scripts/kanam-docker.sh --core generate demo/config.yaml
#
#   # Run 3D CLI generation with PyVista/VTK mesh export (requires the full image)
#   bash scripts/kanam-docker.sh generate my_3d_config.yaml
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="ui"
IMAGE=""
HOST_BIND=""
PORT="8080"
WORKSPACE="${PWD}"
FORCE_BUILD=0
REMAP_USER=1
DRY_RUN=0
CMD_ARGS=()

print_help() {
    sed -n '3,33p' "$0" | sed 's/^# \{0,1\}//'
}

log_info() {
    printf '[kanam-docker] %s\n' "$*" >&2
}

log_err() {
    printf '[kanam-docker] ERROR: %s\n' "$*" >&2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ui)
            MODE="ui"
            shift
            ;;
        --core)
            MODE="core"
            shift
            ;;
        -i|--image)
            [[ $# -ge 2 ]] || { log_err "$1 requires an image tag."; exit 2; }
            IMAGE="$2"
            shift 2
            ;;
        -H|--host)
            [[ $# -ge 2 ]] || { log_err "$1 requires a host address."; exit 2; }
            HOST_BIND="$2"
            shift 2
            ;;
        -p|--port)
            [[ $# -ge 2 ]] || { log_err "$1 requires a port number."; exit 2; }
            PORT="$2"
            shift 2
            ;;
        -w|--workspace)
            [[ $# -ge 2 ]] || { log_err "$1 requires a directory path."; exit 2; }
            WORKSPACE="$2"
            shift 2
            ;;
        --build)
            FORCE_BUILD=1
            shift
            ;;
        --no-user-remap)
            REMAP_USER=0
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        --)
            shift
            CMD_ARGS=("$@")
            break
            ;;
        *)
            CMD_ARGS=("$@")
            break
            ;;
    esac
done

if [[ -z "${IMAGE}" ]]; then
    if [[ "${MODE}" == "core" ]]; then
        IMAGE="kanam-core:latest"
    else
        IMAGE="kanam:latest"
    fi
fi

if [[ ! -d "${WORKSPACE}" ]]; then
    log_err "Workspace directory does not exist: ${WORKSPACE}"
    exit 2
fi
WORKSPACE="$(cd "${WORKSPACE}" && pwd)"

if [[ "${DRY_RUN}" -eq 0 ]] && ! command -v docker >/dev/null 2>&1; then
    log_err "Docker CLI ('docker') not found on PATH. Please install Docker first."
    exit 1
fi

need_build="${FORCE_BUILD}"
if [[ "${need_build}" -eq 0 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        if ! command -v docker >/dev/null 2>&1 || ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
            need_build=1
        fi
    elif ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
        need_build=1
    fi
fi

if [[ "${need_build}" -eq 1 ]]; then
    if [[ ! -f "${REPO_ROOT}/Dockerfile" ]]; then
        log_err "Dockerfile not found at '${REPO_ROOT}/Dockerfile'; cannot build '${IMAGE}'."
        exit 1
    fi
    build_cmd=(docker build --target "${MODE}" -t "${IMAGE}" "${REPO_ROOT}")
    log_info "Building '${IMAGE}' (target=${MODE})..."
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '%q ' "${build_cmd[@]}"
        printf '\n'
    else
        "${build_cmd[@]}"
    fi
fi

run_cmd=(docker run --rm)

if [[ -t 0 && -t 1 ]]; then
    run_cmd+=(-it)
elif [[ ! -t 0 ]]; then
    run_cmd+=(-i)
fi

if [[ "${REMAP_USER}" -eq 1 && "$(uname -s)" == "Linux" ]]; then
    run_cmd+=(--user "$(id -u):$(id -g)")
fi

run_cmd+=(-v "${WORKSPACE}:/workspace")

is_ui_invocation=0
if [[ "${MODE}" == "ui" ]]; then
    if [[ ${#CMD_ARGS[@]} -eq 0 ]]; then
        is_ui_invocation=1
    else
        case "${CMD_ARGS[0]}" in
            kanam-ui|-*)
                is_ui_invocation=1
                ;;
        esac
    fi
fi

if [[ "${is_ui_invocation}" -eq 1 ]]; then
    if [[ -n "${HOST_BIND}" ]]; then
        run_cmd+=(-p "${HOST_BIND}:${PORT}:8080" -e "KANAM_PUBLIC_HOST=${HOST_BIND}")
    else
        run_cmd+=(-p "${PORT}:8080")
    fi
    run_cmd+=(-e "KANAM_PUBLIC_PORT=${PORT}")
fi

run_cmd+=("${IMAGE}")
if [[ ${#CMD_ARGS[@]} -gt 0 ]]; then
    run_cmd+=("${CMD_ARGS[@]}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '%q ' "${run_cmd[@]}"
    printf '\n'
else
    if [[ "${is_ui_invocation}" -eq 1 ]]; then
        log_info "Kanam Studio URL: http://${HOST_BIND:-127.0.0.1}:${PORT}"
    fi
    exec "${run_cmd[@]}"
fi
