#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

sudo apt-get update
sudo apt-get install -y --no-install-recommends python3 python3-venv python3-pip
python3 -m venv "${ROOT_DIR}/.venv"
"${ROOT_DIR}/.venv/bin/pip" install --upgrade pip
"${ROOT_DIR}/.venv/bin/pip" install -e "${ROOT_DIR}[dev]"

source "${ROOT_DIR}/scripts/install-common.sh"
install_jarvis_common_files

echo
echo "Instalacion lista."
echo "Activa el entorno con: source ${ROOT_DIR}/.venv/bin/activate"
echo "Lanzador creado en: ${HOME}/.local/share/applications/jarvis.desktop"
echo "Despues edita ~/.config/jarvis/config.toml y ejecuta: jarvis"
