# Install the board runtime

Use this procedure for a **fresh or replacement lab board**. On the four preconfigured boards, go straight to [Run the sample](README.md#2-run-the-sample).

The Mac needs the full lab runtime, including `board.py`, `inspect_cluster.py` and `make_env.sh`. The destination needs the lab Jetson system image with CUDA-enabled PyTorch in `~/miniforge3/envs/PLLAMA`, plus its registered hostname and SSH host key. Request the matching board archive from the lab operator, or make it from a working installation using the instructions below. Each archive contains the worker code, startup images and model weights for **one specific board role**.

## Install one board

1. Place the archive under `~/vlm-board-bundles/` on the Mac. Select the destination board. This example installs board 10.

   ```sh
   cd ~/Desktop/VLM_PSD
   board=10
   archive="$HOME/vlm-board-bundles/board-$board.tar"
   python3 -B inspect_cluster.py
   python3 -B board.py "$board" hostname
   ```

   Check that the hostname matches your selected board before transferring files.

2. Copy the board archive into a new project directory and create its Python environment. The command below targets a fresh `~/VLM_PSD` on the Jetson. If the directory already exists, inspect that deployment before proceeding.

   ```sh
   python3 -B board.py "$board" bash -c \
       'set -eu; mkdir "$HOME/VLM_PSD"; cd "$HOME/VLM_PSD"; tar -xf -' < "$archive" &&
   python3 -B board.py "$board" bash -s < make_env.sh
   ```

3. Verify the installation. The Python check should print `4.49.0 True`.

   ```sh
   python3 -B board.py "$board" bash -c \
       'cd ~/VLM_PSD && test -f qwen7b/weights/stage.json && test -f qwen7b/forward_one_worker/camera_worker.py'
   python3 -B board.py "$board" VLM_PSD/venv/bin/python -c \
       'import accelerate, safetensors, transformers, torch; print(transformers.__version__, torch.cuda.is_available())'
   ```

Repeat for each board that needs installation, using its own archive. When all four are ready, [run the sample](README.md#2-run-the-sample) to verify that they can load their weights and generate an answer together.

## Prepare an archive from a working board

Run this on the Mac while the source board still has its working installation. Select its role with `board=06`, `07`, `11` or `10`. The model shards are several GB, so choose a destination with enough free space.

```sh
cd ~/Desktop/VLM_PSD
board=10
mkdir -p "$HOME/vlm-board-bundles"
archive="$HOME/vlm-board-bundles/board-$board.tar"
python3 -B board.py "$board" bash -c '
    set -eu
    cd ~/VLM_PSD
    set -- views qwen7b/weights qwen7b/forward_one_worker \
        qwen7b/protocol.py qwen7b/fetch_stage.py qwen7b/eagle_chain_probe.py
    case "$(hostname)" in
        orin-nano-06) set -- "$@" qwen7b/shifted_weights qwen7b/forward_one_weights ;;
        orin-nano-07|orin-nano-11) set -- "$@" qwen7b/shifted_weights qwen7b/four_weights qwen7b/forward_one_weights ;;
        orin-nano-10) set -- "$@" qwen7b/four_weights qwen7b/eagle2_local ;;
        *) exit 1 ;;
    esac
    tar -cf - "$@"
' > "$archive.partial" && mv "$archive.partial" "$archive"
```

Keep the board number in the filename. Restore a board 10 archive to the board 10 role, for example, because it includes the final model layers and the weights used to generate the answer.
