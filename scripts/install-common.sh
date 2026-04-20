#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESKTOP_FILE="${HOME}/.local/share/applications/jarvis.desktop"

create_jarvis_desktop_entry() {
  mkdir -p "$(dirname "${DESKTOP_FILE}")"
  cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Name=Jarvis
Comment=Asistente personal local
Exec=${ROOT_DIR}/.venv/bin/jarvis
TryExec=${ROOT_DIR}/.venv/bin/jarvis
Terminal=true
Categories=Utility;TerminalEmulator;
Keywords=assistant;terminal;linux;
EOF
  chmod 644 "${DESKTOP_FILE}"
}

install_jarvis_common_files() {
  mkdir -p "${HOME}/.config/jarvis"
  if [[ ! -f "${HOME}/.config/jarvis/config.toml" ]]; then
    cp "${ROOT_DIR}/config.example.toml" "${HOME}/.config/jarvis/config.toml"
    echo "Config inicial copiada a ~/.config/jarvis/config.toml"
  fi

  create_jarvis_desktop_entry
}
