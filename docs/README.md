# Run four camera views on four devices

From one controller computer, give the model four JPEGs. It returns a numbered list with one visible object and one suggested observation task for each image. You can use your own device names and network. The tested setup used four Jetson Orin Nano boards.

## What you need

- A controller with Python 3, OpenSSH, and the full VLM_PSD controller runtime (the directory containing `qwen7b/compare_sd.py`). This repository supplies the operator guide and launcher. Obtain the runtime and four matching worker packages from your deployment provider.
- Four compatible GPU devices, each with one worker role installed. For fresh devices, follow [Install the workers](DEPLOY.md). If your workers are already installed, start below.

## 1. Choose the device order and check SSH

Choose which physical device runs each role. Use that same order for the hosts and the four images every time you run the launcher.

| Position | Role package | Image |
|---|---|---|
| 1 | Input and first model stage | First camera |
| 2 | Second stage | Second camera |
| 3 | Third stage | Third camera |
| 4 | Final stage and answer generation | Fourth camera |

The examples use `view-a`, `view-b`, `view-c` and `view-d` as SSH aliases. Replace them with your own aliases or `user@hostname` destinations. The controller opens all four connections. Ethernet, Wi-Fi, a VPN or an SSH jump host can work as long as the controller can reach each device. Configure usernames, ports, keys and any `ProxyJump` in your usual SSH config.

Verify each device's SSH host key on first connection, then check that all four accept a non-interactive login:

```sh
for host in view-a view-b view-c view-d; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" hostname
done
```

You should see the four hostnames you assigned to the roles.

## 2. Run your images

From the checkout containing `docs/run_views.py`, set the path to your controller runtime and run:

```sh
export VLM_PSD_HOME="/path/to/your/controller-runtime"
python3 docs/run_views.py --hosts view-a view-b view-c view-d \
    ./photos/front.jpg ./photos/left.jpg ./photos/right.jpg ./photos/rear.jpg
```

All four image paths are on the **controller**. The launcher sends each image to the corresponding worker, loads the model and prints the answer. Item 1 refers to `front.jpg` in this example. The first run can take time while the workers load their weights. They exit when the command finishes.

If your runtime includes the sample images and manifest under `results/4b-four-views/`, you can try the same command without image paths:

```sh
python3 docs/run_views.py --hosts view-a view-b view-c view-d
```

If you already use the original managed-inventory deployment, you can omit `--hosts` to keep its existing SSH configuration.
