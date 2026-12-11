#!/usr/bin/env bash
# Copy the committed checkout over SSH; worker credentials stay on the controller.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: bash scripts/deploy-workers.sh FIRST SECOND THIRD LAST" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
worker_dir=${WORKER_DIR:-vlm-four-view}
base_python=${BASE_PYTHON:-python3}
[[ "$worker_dir" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "WORKER_DIR must be one directory name" >&2; exit 2; }
[[ "$base_python" =~ ^[a-zA-Z0-9_./-]+$ ]] || { echo "Use a Python executable name or absolute path" >&2; exit 2; }
hosts=("$@")
for ((i=0;i<4;i++)); do
    [[ -n "${hosts[i]}" && "${hosts[i]}" != -* ]] || exit 2
    for ((j=0;j<i;j++)); do [[ "${hosts[i]}" != "${hosts[j]}" ]] || { echo "Use four distinct destinations" >&2; exit 2; }; done
done
deploy() {
    local role=$1 host=$2
    git archive HEAD | ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -- "$host" "
        set -eu
        cd ~
        if mkdir '$worker_dir' 2>/dev/null; then touch '$worker_dir/.four-view-install'; fi
        cd '$worker_dir'
        test -f .four-view-install || { echo 'Choose a fresh WORKER_DIR' >&2; exit 1; }
        exec 8>.deploy.lock
        flock -n 8 || { echo 'Another deploy is running here' >&2; exit 1; }
        if test -e .worker-role; then test \"\$(cat .worker-role)\" = '$role'; fi
        tar xf -
        BASE_PYTHON='$base_python' bash scripts/install-worker.sh '$role'
    "
}
pids=()
for ((i=0;i<4;i++)); do
    deploy "$((i+1))" "${hosts[i]}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
