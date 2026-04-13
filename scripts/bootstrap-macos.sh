#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_VERSION="${IRODORI_PYTHON_VERSION:-3.10}"
AUTO_YES="${IRODORI_ASSUME_YES:-0}"

confirm() {
  local prompt="$1"
  if [[ "$AUTO_YES" == "1" ]]; then
    return 0
  fi
  printf "%s [y/N] " "$prompt"
  read -r reply
  [[ "$reply" =~ ^[Yy]$ ]]
}

add_user_local_bin_to_path() {
  if [[ -d "${HOME}/.local/bin" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
}

ensure_uv() {
  add_user_local_bin_to_path
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi

  echo "uv is required for setup."
  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is not available, so uv cannot be installed automatically."
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
  fi

  if ! confirm "Install uv now using the official Astral installer?"; then
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
  fi

  curl -LsSf https://astral.sh/uv/install.sh | sh
  add_user_local_bin_to_path

  if ! command -v uv >/dev/null 2>&1; then
    echo "uv installation finished, but uv was not found on PATH."
    echo "Restart Terminal and run this script again."
    exit 1
  fi
}

ensure_ffmpeg() {
  if command -v ffmpeg >/dev/null 2>&1; then
    return 0
  fi

  echo "ffmpeg is required."
  if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is not installed."
    echo "Install Homebrew first: https://brew.sh/"
    echo "Then run: brew install ffmpeg"
    exit 1
  fi

  if ! confirm "Install ffmpeg now with Homebrew?"; then
    echo "Install ffmpeg first with: brew install ffmpeg"
    exit 1
  fi

  brew install ffmpeg
}

ensure_xcode_cli_tools() {
  if xcode-select -p >/dev/null 2>&1; then
    return 0
  fi

  echo "Xcode Command Line Tools are required."
  if confirm "Open the installer now?"; then
    xcode-select --install || true
  fi
  echo "After the Command Line Tools finish installing, run this launcher again."
  exit 1
}

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This bootstrap script is intended for macOS."
  exit 1
fi

ensure_uv
ensure_ffmpeg
ensure_xcode_cli_tools

echo "[1/4] Installing Python ${PYTHON_VERSION} with uv..."
uv python install "${PYTHON_VERSION}"

echo "[2/4] Creating project-local .venv..."
uv venv --python "${PYTHON_VERSION}" .venv

echo "[3/4] Syncing locked dependencies into .venv..."
uv sync --frozen --python .venv/bin/python

echo "[4/4] Verifying runtime backends..."
BACKEND_REPORT="$(
  .venv/bin/python - <<'PY'
import platform

import torch

print(f"python={platform.python_version()}")
print(f"torch={torch.__version__}")
print(f"mps_available={bool(torch.backends.mps.is_available())}")
print(f"cuda_available={bool(torch.cuda.is_available())}")
PY
)"

echo "${BACKEND_REPORT}"
echo
echo "Setup complete."
echo "- Local environment: ${ROOT_DIR}/.venv"
echo "- Launch GUI: ./scripts/run-voicedesign.sh"
echo "- CPU fallback: ./scripts/run-voicedesign.sh --cpu"
echo "- First generation downloads about 2.05 GB of model weights and about 430 MB of codec weights into the Hugging Face cache."
