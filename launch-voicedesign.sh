#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

SERVER_NAME="${IRODORI_SERVER_NAME:-127.0.0.1}"
SERVER_PORT="${IRODORI_SERVER_PORT:-7861}"
DEFAULT_DEVICE="auto"
OPEN_BROWSER=1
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
    --no-browser)
      OPEN_BROWSER=0
      shift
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

BROWSER_HOST="${SERVER_NAME}"
if [[ "${BROWSER_HOST}" == "0.0.0.0" ]]; then
  BROWSER_HOST="127.0.0.1"
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Local .venv not found. Running first-time setup..."
  ./scripts/bootstrap-macos.sh
fi

APP_PID=""
cleanup() {
  if [[ -n "${APP_PID}" ]] && kill -0 "${APP_PID}" >/dev/null 2>&1; then
    kill "${APP_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting Irodori-TTS VoiceDesign..."
echo "- URL: http://${SERVER_NAME}:${SERVER_PORT}"
echo "- Device: ${DEFAULT_DEVICE}"
echo "- Stop: Ctrl+C"

.venv/bin/python app_voicedesign_simple.py \
  --server-name "${SERVER_NAME}" \
  --server-port "${SERVER_PORT}" \
  --default-device "${DEFAULT_DEVICE}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} &
APP_PID=$!

if [[ "${OPEN_BROWSER}" == "1" ]]; then
  for _ in {1..120}; do
    if curl -fsS "http://${SERVER_NAME}:${SERVER_PORT}/" >/dev/null 2>&1; then
      open "http://${BROWSER_HOST}:${SERVER_PORT}/" || true
      break
    fi
    sleep 1
  done
fi

wait "${APP_PID}"
