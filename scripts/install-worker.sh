#!/usr/bin/env bash
# Run on a Linux GPU worker, from a fresh checkout or extracted Git archive.
set -eu
case "${1:-}" in
  1|2|3|4) role=$1 ;;
  *) echo "Usage: bash scripts/install-worker.sh ROLE  (1, 2, 3 or 4)" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
exec 9>.worker-install.lock
flock -n 9 || { echo "Another installation is running here." >&2; exit 1; }
if test -e .worker-role; then
    test "$(cat .worker-role)" = "$role" || { echo "This directory belongs to a different role." >&2; exit 1; }
elif test -e qwen7b/weights || test -e qwen7b/eagle2_local; then
    echo "Use a fresh installation directory, or resume an installation with its .worker-role file." >&2
    exit 1
fi
echo "$role" > .worker-role
if ! test -x venv/bin/python; then
    "${BASE_PYTHON:-python3}" -m venv --system-site-packages venv
fi
venv/bin/python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Install a CUDA-enabled PyTorch build for this device in venv, then retry.")
print("CUDA device:", torch.cuda.get_device_name(), "PyTorch:", torch.__version__, flush=True)
PY
venv/bin/python -m pip install --disable-pip-version-check -r requirements-worker.txt
cd qwen7b
export HF_HUB_DISABLE_XET=1
../venv/bin/python -Bu prepare_role.py "$role"
