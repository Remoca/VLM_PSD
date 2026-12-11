# Install the workers

Use this guide to install the existing four-worker model on your devices. The controller can be any computer that runs the Python launcher and can SSH to all four workers. The workers need a compatible Linux, CUDA and PyTorch environment. The reference deployment was tested on four Jetson Orin Nano boards. Other GPU hardware needs its own compatibility and memory check.

## Before installing

1. Assign your four SSH destinations to roles 1 through 4 in [the quickstart](README.md). The examples below call them `view-a` through `view-d`.
2. Obtain the full controller runtime and **one matching archive per role** from your deployment provider. The commands below assume the archives contain `qwen7b/` and `views/` at the top level. The role determines which weights the worker loads. If you already maintain a working installation, the last section shows how to export these archives.
3. On each worker, identify the Python interpreter for its CUDA-enabled PyTorch installation. It must have access to that device's compatible PyTorch and torchvision builds. Confirm there is enough storage for its archive contents and free GPU memory to load the shard. Use the SSH account that will run the worker.

## Install one role

On the **controller**, select a destination and its archive. For example, to install role 1:

```sh
host=view-a
archive=./bundles/role-1.tar
ssh "$host" hostname
tar -tf "$archive" | head
```

Confirm the destination and role. The worker starts from `~/VLM_PSD` on each device. The following command creates a fresh directory and stops if it already exists:

```sh
ssh "$host" 'set -eu; mkdir "$HOME/VLM_PSD"; cd "$HOME/VLM_PSD"; tar -xf -' < "$archive"
```

On the **worker**, create the environment using the Python interpreter you identified above. Replace the example path with the actual one. The model workers use Transformers 4.49.0.

```sh
cd ~/VLM_PSD
base_python=/path/to/cuda-enabled/python
"$base_python" -c 'import torch, torchvision; print(torch.cuda.is_available())'
"$base_python" -m venv --system-site-packages venv
venv/bin/python -m pip install 'transformers==4.49.0' accelerate safetensors Pillow
venv/bin/python -c 'import accelerate, safetensors, torch, torchvision, transformers; print(transformers.__version__, torch.cuda.is_available())'
```

The first check should print `True`; the last should print `4.49.0 True`. Repeat for roles 2, 3 and 4, changing both the SSH destination and the archive. Then [run four images from the controller](README.md#2-run-your-images) to check the entire installation.

## Export role archives from an existing deployment

For operators who already have working devices with this runtime layout: select the **source role** and its SSH destination. The example exports role 1. Change the pair together for each remaining role. Each archive can occupy several GB on the controller.

```sh
role=1
host=view-a
mkdir -p bundles
archive="bundles/role-$role.tar"
ssh "$host" bash -s -- "$role" > "$archive.partial" <<'REMOTE'
set -eu
role=$1
cd ~/VLM_PSD
set -- views qwen7b/weights qwen7b/forward_one_worker \
    qwen7b/protocol.py qwen7b/fetch_stage.py qwen7b/eagle_chain_probe.py
case "$role" in
    1) set -- "$@" qwen7b/shifted_weights qwen7b/forward_one_weights ;;
    2|3) set -- "$@" qwen7b/shifted_weights qwen7b/four_weights qwen7b/forward_one_weights ;;
    4) set -- "$@" qwen7b/four_weights qwen7b/eagle2_local ;;
    *) exit 1 ;;
esac
tar -cf - "$@"
REMOTE
if [ "$?" -eq 0 ]; then mv "$archive.partial" "$archive"; fi
```

Label archives by role when moving them to another network or replacing devices. Roles 2 and 3 have similar directory structures but contain different model layers.
