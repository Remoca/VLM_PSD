# Four-camera inference on four GPU devices

Run Qwen2.5-VL-7B-Instruct on four JPEGs. The model returns one numbered observation and one suggested next task per camera. The controller and worker source code, installer, and sample manifest are included here. Installation downloads the model weights directly from their publishers.

## 1. Prepare the devices

You need a macOS or Linux controller with Git, Python 3.10+ and OpenSSH, plus four Linux GPU workers with Python and CUDA-enabled PyTorch. The tested hardware is four 8 GB Jetson Orin Nano boards. If you're starting with a fresh OS, follow [Set up CUDA and Python](DEPLOY.md#1-set-up-cuda-and-python) on each worker first.

Use any four SSH destinations you control. The examples call them `view-a`, `view-b`, `view-c` and `view-d`. Assign them in that order and use the same order for every command. The controller must reach each host; configure ports, keys or a jump host in your normal SSH config. Confirm each host key on first login and verify passwordless access:

```sh
for host in view-a view-b view-c view-d; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" hostname
done
```

## 2. Clone and deploy

On the controller, using an account with access to this repository:

```sh
git clone https://github.com/Remoca/VLM_PSD.git
cd VLM_PSD
bash scripts/deploy-workers.sh view-a view-b view-c view-d
```

The installer sends the checked-out commit to each worker, creates a Python environment under `~/vlm-four-view`, downloads that worker's model layers, and prepares the fourth worker's draft model. Wait for **Role 1 ready** through **Role 4 ready** and a successful command exit. If the CUDA-enabled Python on your workers has a different path, set `BASE_PYTHON` as described in the [deployment guide](DEPLOY.md).

## 3. Run the example or supply your own images

From the same checkout on the controller:

```sh
python3 docs/run_views.py --hosts view-a view-b view-c view-d
```

The first sample run downloads four COCO images on the controller and checks their hashes. On each run, the workers load the model. The terminal prints the answer and the response time, then the workers exit.

To use your own images, pass four JPEG paths on the controller in the same order as the hosts:

```sh
python3 docs/run_views.py --hosts view-a view-b view-c view-d \
    photos/front.jpg photos/left.jpg photos/right.jpg photos/rear.jpg
```

Item 1 in the answer corresponds to `front.jpg`. You can use absolute paths or paths relative to your current directory. For installation details, download locations and troubleshooting, see [Deploy from a fresh checkout](DEPLOY.md).
