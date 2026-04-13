#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

IGNORE_DIRS=(
  "./.git/*"
  "./.venv/*"
  "./.ruff_cache/*"
  "./__pycache__/*"
  "./gradio_outputs/*"
  "./gradio_outputs_voicedesign/*"
  "./outputs/*"
)

WEIGHT_PATTERNS=(
  "*.pt"
  "*.pth"
  "*.ckpt"
  "*.safetensors"
  "*.bin"
)

matches=()

for pattern in "${WEIGHT_PATTERNS[@]}"; do
  while IFS= read -r path; do
    skip=0
    for ignore in "${IGNORE_DIRS[@]}"; do
      if [[ "$path" == $ignore ]]; then
        skip=1
        break
      fi
    done
    if [[ "$skip" -eq 0 ]]; then
      matches+=("${path#./}")
    fi
  done < <(find . -type f -name "$pattern" | sort)
done

if [[ "${#matches[@]}" -gt 0 ]]; then
  echo "Distribution check failed."
  echo "The following weight-like files exist in the repository tree and should not be published:"
  printf ' - %s\n' "${matches[@]}"
  exit 1
fi

echo "Distribution check passed."
echo "No model or codec weight files were found in the publishable tree."
