# Run four camera views on Jetson Orin Nano

Give the model four JPEGs. It returns a numbered list with one visible object and one suggested observation task for each camera, in the order you supplied the images. Run the commands below on the lab Mac.

## 1. Connect to the boards

You need campus network access, the lab Mac's existing SSH access to boards **06, 07, 11 and 10**, and the lab runtime in `~/Desktop/VLM_PSD`. This GitHub repository provides the guide and launcher. The lab runtime supplies the model code, sample images and local device configuration.

From the runtime directory, refresh the board addresses and check the connections:

```sh
cd ~/Desktop/VLM_PSD
python3 -B inspect_cluster.py
for board in 06 07 11 10; do python3 -B board.py "$board" hostname; done
```

You should see `orin-nano-06`, `orin-nano-07`, `orin-nano-11` and `orin-nano-10`. If an address changes, run the check again. If the SSH host key differs, verify the device identity with the lab operator.

**The four lab boards already have the model installed.** For a fresh or replacement board, follow [Install the board runtime](DEPLOY.md) before continuing.

## 2. Run the sample

If the launcher is missing from the Mac runtime directory, get a separate copy of this guide:

```sh
git clone https://github.com/Remoca/VLM_PSD.git ~/vlm-guide
cd ~/vlm-guide
```

From the directory containing `docs/run_views.py`, run:

```sh
python3 docs/run_views.py
```

The launcher starts the workers, loads the model and sends four sample images. Allow time for the weights to load before the first answer appears. You should see four numbered observations followed by a response time. The workers exit when the command finishes.

## 3. Use your own images

Pass four JPEG files in camera order **06, 07, 11, 10**. The first answer refers to the first file. You can use absolute paths or paths relative to your current directory.

```sh
python3 docs/run_views.py ./photos/robot06.jpg ./photos/robot07.jpg \
    ./photos/robot11.jpg ./photos/robot10.jpg
```

If your full Mac runtime is somewhere else, add `--runtime /path/to/VLM_PSD` to either launcher command. Use the runtime folder containing `board.py` and `qwen7b/`. The launcher selects the tested four-board configuration automatically.
