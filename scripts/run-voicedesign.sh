#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Missing .venv. Run ./scripts/bootstrap-macos.sh first."
  exit 1
fi

SERVER_NAME="${IRODORI_SERVER_NAME:-127.0.0.1}"
SERVER_PORT="${IRODORI_SERVER_PORT:-7861}"
DEFAULT_DEVICE="auto"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)
      DEFAULT_DEVICE="cpu"
      shift
      ;;
    --mps)
      DEFAULT_DEVICE="mps"
      shift
      ;;
    --host)
      SERVER_NAME="$2"
      shift 2
      ;;
    --port)
      SERVER_PORT="$2"
      shift 2
      ;;
    --share|--debug)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --default-checkpoint|--default-precision)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "Launching Irodori-TTS VoiceDesign on http://${SERVER_NAME}:${SERVER_PORT}"
exec .venv/bin/python app_voicedesign_simple.py \
  --server-name "${SERVER_NAME}" \
  --server-port "${SERVER_PORT}" \
  --default-device "${DEFAULT_DEVICE}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
