#!/usr/bin/env bash
# ==============================================================================
# ShapeForge Guided Installer (Linux & macOS)
# ==============================================================================
# Creates a self-contained ShapeForge installation (Python 3.14 + virtual
# environment + UI dependencies powered by `uv`) inside a chosen directory and
# generates a ready-to-run browser launcher script (`launch-shapeforge-ui.sh`).
#
# Usage:
#   bash scripts/install.sh [OPTIONS]
#
# Options:
#   --dir PATH         Installation directory (default: $HOME/shapeforge-studio)
#   --source SPEC      Package spec or local path to install
#   --from-repo [PATH] Install from local repository checkout with [ui] extras
#   --pypi             Install shapeforge[ui] from PyPI (even inside a checkout)
#   --upgrade          Upgrade ShapeForge packages in an existing installation
#   --uninstall        Remove a ShapeForge installation created by this script
#   --launch           Launch ShapeForge Studio immediately after installation
#   -y, --yes          Non-interactive mode (accept defaults without prompting)
#   -h, --help         Show this help message and exit
# ==============================================================================

set -euo pipefail

DEFAULT_DIR="${HOME}/shapeforge-studio"
INSTALL_DIR=""
PACKAGE_SPEC=""
FORCE_PYPI=0
UPGRADE=0
UNINSTALL=0
AUTO_YES=0
LAUNCH_AFTER=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_REPO="$(cd "${SCRIPT_DIR}/.." 2>/dev/null && pwd || true)"

print_help() {
    sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//'
}

log_info() {
    printf '[shapeforge-install] %s\n' "$*"
}

log_warn() {
    printf '[shapeforge-install] WARNING: %s\n' "$*" >&2
}

log_err() {
    printf '[shapeforge-install] ERROR: %s\n' "$*" >&2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            [[ $# -ge 2 ]] || { log_err "--dir requires a path argument."; exit 2; }
            INSTALL_DIR="$2"
            shift 2
            ;;
        --source)
            [[ $# -ge 2 ]] || { log_err "--source requires a package spec."; exit 2; }
            PACKAGE_SPEC="$2"
            shift 2
            ;;
        --from-repo)
            if [[ $# -ge 2 && "$2" != -* ]]; then
                PACKAGE_SPEC="${2}[ui]"
                shift 2
            elif [[ -n "${CANDIDATE_REPO}" && -f "${CANDIDATE_REPO}/pyproject.toml" ]]; then
                PACKAGE_SPEC="${CANDIDATE_REPO}[ui]"
                shift
            else
                log_err "--from-repo passed, but no pyproject.toml found near script."
                exit 2
            fi
            ;;
        --pypi)
            FORCE_PYPI=1
            shift
            ;;
        --upgrade)
            UPGRADE=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --launch)
            LAUNCH_AFTER=1
            shift
            ;;
        -y|--yes)
            AUTO_YES=1
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            log_err "Unknown option: $1 (use --help for usage)"
            exit 2
            ;;
    esac
done

expand_path() {
    local p="$1"
    if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
    elif [[ "$p" == "~/"* ]]; then
        printf '%s/%s\n' "$HOME" "${p#~/}"
    else
        printf '%s\n' "$p"
    fi
}

# Prompt for install directory if not provided via --dir
if [[ -z "${INSTALL_DIR}" ]]; then
    if [[ "${AUTO_YES}" -eq 1 || ! -t 0 ]]; then
        INSTALL_DIR="${DEFAULT_DIR}"
    else
        printf 'Enter installation directory [%s]: ' "${DEFAULT_DIR}"
        read -r user_dir || true
        INSTALL_DIR="${user_dir:-$DEFAULT_DIR}"
    fi
fi

INSTALL_DIR="$(expand_path "${INSTALL_DIR}")"
if command -v python3 >/dev/null 2>&1; then
    INSTALL_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${INSTALL_DIR}")"
elif [[ "${INSTALL_DIR}" != /* ]]; then
    INSTALL_DIR="$(pwd)/${INSTALL_DIR}"
fi

if [[ "${UNINSTALL}" -eq 1 ]]; then
    MARKER="${INSTALL_DIR}/.shapeforge-install"
    if [[ ! -f "${MARKER}" ]]; then
        log_err "Refusing to remove '${INSTALL_DIR}': '.shapeforge-install' marker not found."
        exit 1
    fi
    if [[ "${AUTO_YES}" -eq 0 && -t 0 ]]; then
        printf "Remove ShapeForge installation at '%s'? [y/N]: " "${INSTALL_DIR}"
        read -r confirm || true
        if [[ ! "${confirm}" =~ ^[Yy]$ ]]; then
            log_info "Uninstall cancelled."
            exit 0
        fi
    fi
    rm -rf "${INSTALL_DIR}"
    log_info "Removed '${INSTALL_DIR}'."
    exit 0
fi

# Determine package spec if not explicitly given
if [[ -z "${PACKAGE_SPEC}" ]]; then
    if [[ "${FORCE_PYPI}" -eq 0 && -n "${CANDIDATE_REPO}" && -f "${CANDIDATE_REPO}/pyproject.toml" ]] \
       && grep -q 'name = "shapeforge"' "${CANDIDATE_REPO}/pyproject.toml" 2>/dev/null; then
        PACKAGE_SPEC="${CANDIDATE_REPO}[ui]"
    else
        PACKAGE_SPEC="shapeforge[ui]"
    fi
fi

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    for candidate in "${HOME}/.local/bin/uv" "${HOME}/.cargo/bin/uv"; do
        if [[ -x "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done

    log_info "'uv' not found; installing standalone uv binary (no system Python required)..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        log_err "Neither 'curl' nor 'wget' is available to install 'uv'."
        exit 1
    fi

    for candidate in "${HOME}/.local/bin/uv" "${HOME}/.cargo/bin/uv" "$(command -v uv 2>/dev/null || true)"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done

    log_err "Failed to locate 'uv' after installation."
    exit 1
}

log_info "Target directory : ${INSTALL_DIR}"
log_info "Package spec     : ${PACKAGE_SPEC}"

if [[ "$(uname -s)" == "Linux" ]] && command -v ldconfig >/dev/null 2>&1; then
    if ! ldconfig -p 2>/dev/null | grep -q 'libGL\.so\.1'; then
        log_warn "System library 'libGL.so.1' was not detected."
        log_warn "Interactive browser WebGL rendering works, but off-screen 3D PNG/PDF exports"
        log_warn "may require installing Mesa OpenGL (e.g., 'sudo apt install libgl1')."
    fi
fi

UV_BIN="$(ensure_uv)"
log_info "Using uv         : $("${UV_BIN}" --version)"

mkdir -p "${INSTALL_DIR}"

if ! "${UV_BIN}" python find 3.14 >/dev/null 2>&1; then
    log_info "Downloading Python 3.14 runtime via uv..."
    "${UV_BIN}" python install 3.14
else
    log_info "Using existing Python 3.14 runtime."
fi

VENV_DIR="${INSTALL_DIR}/.venv"
if [[ ! -d "${VENV_DIR}" || "${UPGRADE}" -eq 0 ]]; then
    log_info "Creating virtual environment at ${VENV_DIR}..."
    "${UV_BIN}" venv "${VENV_DIR}" --python 3.14 --clear
fi

VENV_PY="${VENV_DIR}/bin/python"

log_info "Installing ShapeForge + Web UI dependencies (this may download ~300-500 MB on first run)..."
if [[ "${UPGRADE}" -eq 1 ]]; then
    "${UV_BIN}" pip install --python "${VENV_PY}" --upgrade "${PACKAGE_SPEC}"
else
    "${UV_BIN}" pip install --python "${VENV_PY}" "${PACKAGE_SPEC}"
fi

# Write marker & launcher scripts
cat > "${INSTALL_DIR}/.shapeforge-install" <<EOF
install_dir=${INSTALL_DIR}
package_spec=${PACKAGE_SPEC}
python_version=$("${VENV_PY}" -c 'import sys; print(sys.version.split()[0])')
EOF

LAUNCHER="${INSTALL_DIR}/launch-shapeforge-ui.sh"
cat > "${LAUNCHER}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/.venv/bin/shapeforge-ui" "$@"
EOF
chmod +x "${LAUNCHER}"

CLI_WRAPPER="${INSTALL_DIR}/shapeforge"
cat > "${CLI_WRAPPER}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/.venv/bin/shapeforge" "$@"
EOF
chmod +x "${CLI_WRAPPER}"

if [[ "$(uname -s)" == "Darwin" ]]; then
    MAC_LAUNCHER="${INSTALL_DIR}/Launch-ShapeForge-UI.command"
    cat > "${MAC_LAUNCHER}" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
./launch-shapeforge-ui.sh
EOF
    chmod +x "${MAC_LAUNCHER}"
fi

cat > "${INSTALL_DIR}/README.txt" <<EOF
ShapeForge Studio Installation
==============================

Installed in: ${INSTALL_DIR}

1. Start the Interactive Browser UI:
   ${LAUNCHER}
   (Pass '--server --port 8080' if running headless on a remote machine.)

2. Run the ShapeForge CLI:
   ${CLI_WRAPPER} path/to/config.yaml

3. Uninstall cleanly:
   rm -rf "${INSTALL_DIR}"
EOF

log_info "Installation complete!"
log_info "Start ShapeForge UI in your browser with:"
log_info "  ${LAUNCHER}"

if [[ "${LAUNCH_AFTER}" -eq 1 ]]; then
    exec "${LAUNCHER}"
fi
