#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/.venv}"
BOOTSTRAP_DIR="${SCRIPT_DIR}/.bootstrap"
SETTINGS_PATH="${SETTINGS_PATH:-${SCRIPT_DIR}/settings.yaml}"
PROJECT_EXTRAS="${PROJECT_EXTRAS:-}"

version_ok() {
    "$1" -c 'import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 14) else 1)'
}

python_version() {
    "$1" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))'
}

find_python() {
    local candidates=()

    if [[ -n "${PYTHON:-}" ]]; then
        candidates+=("${PYTHON}")
    fi

    candidates+=(python3.13 python3.12 python3 python)

    local candidate
    for candidate in "${candidates[@]}"; do
        if command -v "${candidate}" >/dev/null 2>&1 && version_ok "${candidate}"; then
            command -v "${candidate}"
            return 0
        fi
    done

    return 1
}

ensure_pip() {
    local python="$1"

    if "${python}" -m pip --version >/dev/null 2>&1; then
        return 0
    fi

    if "${python}" -m ensurepip --upgrade >/dev/null 2>&1; then
        return 0
    fi

    echo "pip is not available in ${VENV_DIR} and ensurepip could not install it." >&2
    echo "Install pip for this Python interpreter or recreate the virtualenv with pip enabled." >&2
    return 1
}

create_venv() {
    local python="$1"

    if "${python}" -m venv "${VENV_DIR}"; then
        return 0
    fi

    echo "python -m venv failed; bootstrapping virtualenv with pip"
    mkdir -p "${BOOTSTRAP_DIR}"
    "${python}" -m pip install --upgrade --target "${BOOTSTRAP_DIR}" virtualenv
    PYTHONPATH="${BOOTSTRAP_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${python}" -m virtualenv "${VENV_DIR}"
}

if [[ -x "${VENV_DIR}/bin/python" ]]; then
    VENV_PYTHON="${VENV_DIR}/bin/python"
    if ! version_ok "${VENV_PYTHON}"; then
        echo "Existing virtualenv uses Python $(python_version "${VENV_PYTHON}"), but this project requires >=3.12,<3.14." >&2
        echo "Remove ${VENV_DIR} or set VENV_DIR to a virtualenv created with Python 3.12 or 3.13." >&2
        exit 1
    fi
else
    BASE_PYTHON="$(find_python || true)"
    if [[ -z "${BASE_PYTHON}" ]]; then
        echo "Could not find a compatible Python interpreter. This project requires Python >=3.12,<3.14." >&2
        echo "Set PYTHON=/path/to/python3.12 or PYTHON=/path/to/python3.13 and run this script again." >&2
        exit 1
    fi

    echo "Creating virtualenv at ${VENV_DIR} using Python $(python_version "${BASE_PYTHON}")"
    create_venv "${BASE_PYTHON}"
    VENV_PYTHON="${VENV_DIR}/bin/python"
fi

ensure_pip "${VENV_PYTHON}"

if [[ ! -f "${SETTINGS_PATH}" && -f "${SCRIPT_DIR}/settings.example.yaml" ]]; then
    echo "Creating ${SETTINGS_PATH} from settings.example.yaml"
    cp "${SCRIPT_DIR}/settings.example.yaml" "${SETTINGS_PATH}"
fi

if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
    echo "Installing dependencies"
    "${VENV_PYTHON}" -m pip install --upgrade pip setuptools wheel
    if [[ -n "${PROJECT_EXTRAS}" ]]; then
        "${VENV_PYTHON}" -m pip install -e "${SCRIPT_DIR}[${PROJECT_EXTRAS}]"
    else
        "${VENV_PYTHON}" -m pip install -e "${SCRIPT_DIR}"
    fi
fi

export SETTINGS_PATH
echo "Starting Real-Time STT Service with settings from ${SETTINGS_PATH}"
exec "${VENV_PYTHON}" -m src
