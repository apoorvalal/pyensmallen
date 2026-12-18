#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCS_PYTHON="${DOCS_PYTHON:-${ROOT_DIR}/.venv/bin/python}"

# Import the installed package, even when invoked from the repository root.
"${DOCS_PYTHON}" -I "${ROOT_DIR}/scripts/optimizer_reference.py"
exec quarto render "${ROOT_DIR}/docs" "$@"
