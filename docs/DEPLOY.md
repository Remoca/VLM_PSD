# Deploy from a fresh checkout

Run the SSH and Git commands on the controller. Only the controller needs access to this private GitHub repository. The workers get the source over SSH and download public model files over HTTPS.

## 1. Set up CUDA and Python

- **Controller:** install Git, OpenSSH and Python 3.10 or later. The launcher uses the Python standard library.
- **Each worker:** use Linux with Bash, tar, `flock`, Python with `venv`, and a CUDA-capable PyTorch installation. On a new Jetson, install JetPack and the NVIDIA PyTorch build for that JetPack version. On other Linux NVIDIA devices, use the PyTorch installer for your GPU driver. [NVIDIA Jetson installation instructions](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) · [PyTorch installation instructions](https://pytorch.org/get-started/locally/)
- **Resources:** this version was tested with 8 GB Orin Nano devices, Python 3.10 and NVIDIA PyTorch 2.5.0a0. Free the GPU for the worker. Allow several GB of disk per device; budget about 15 GB on the final worker for the model stage, downloaded draft and converted FP16 copy, plus space for the Python environment. Setup needs access to PyPI and Hugging Face. The sample additionally uses public COCO images; custom JPEGs stay on your devices during inference.

On each worker, check the Python you intend to use:

```sh
python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The last value must be `True`. If your GPU-enabled interpreter lives elsewhere, use its full path in this check and as `BASE_PYTHON` when deploying. The installer creates a venv with access to system site packages and checks CUDA inside that venv before installing the other dependencies. If the base interpreter is itself an isolated venv, install the device-compatible PyTorch build into the new worker venv if it cannot see that build.

## 2. Install all four roles

Clone the repository on the controller, then run the deployment command from the checkout:

```sh
git clone https://github.com/Remoca/VLM_PSD.git
cd VLM_PSD
bash scripts/deploy-workers.sh view-a view-b view-c view-d
```

Replace the names with your SSH aliases or `user@host` destinations. Configure each alias on the controller and verify its host key before deploying. Wi-Fi, wired networks and SSH jump hosts all use the same command. The order selects the package to download:

| Role | Example host | Target model layers (inclusive) | Additional components |
|---|---|---|---|
| 1 | view-a | 0–3 | Image encoder, tokenizer and input embeddings |
| 2 | view-b | 4–12 | |
| 3 | view-c | 13–21 | |
| 4 | view-d | 22–27 | Output head, local draft model and its input embeddings |

If all workers use a different Python executable, prefix the command with `BASE_PYTHON=/absolute/path/to/python`. To install into a different directory under each remote user's home, set `WORKER_DIR` to a single directory name and keep it set when you run the launcher.

```sh
export WORKER_DIR=vlm-demo
BASE_PYTHON=/opt/gpu-python/bin/python bash scripts/deploy-workers.sh view-a view-b view-c view-d
python3 docs/run_views.py --hosts view-a view-b view-c view-d
```

**Different Python paths per worker?** Transfer and install one role at a time. Example for role 2 on a fresh device:

```sh
git archive HEAD | ssh view-b 'set -eu; mkdir "$HOME/vlm-four-view"; cd "$HOME/vlm-four-view"; tar xf -'
ssh view-b 'cd ~/vlm-four-view && BASE_PYTHON=/opt/gpu-python/bin/python bash scripts/install-worker.sh 2'
```

Repeat with role numbers 1, 3 and 4 on the other hosts. A manual installation can be resumed by repeating its install command. The four-host deployer resumes directories that it created itself.

## 3. Check the installation

Each successful worker prints `Role N ready`. Run the [four-image example](README.md#3-run-the-example-or-supply-your-own-images). A complete run should print the model's numbered answer and a response time. For your own inputs, pass four JPEGs on the controller; no sample files or startup JPEGs need to be installed on the workers.

| Symptom | What to check |
|---|---|
| SSH fails before setup | Test `ssh -o BatchMode=yes HOST hostname` for the failing host. Verify the destination, host key and account. |
| CUDA is unavailable | Check `venv/bin/python` inside the worker installation. Install a PyTorch build compatible with that device's CUDA/JetPack version. |
| Download is interrupted | Check worker disk space and HTTPS access. Rerun the installer for the same role in the same directory. Completed target shard files can be reused. |
| Wrong role or layer range | Keep the host order identical between install and run. Use a fresh directory when assigning a new role. |
| Worker exits at model load | Check its SSH stderr for the first error. Check GPU memory and that installation finished for this role. |

### Model sources

The target downloader reads only the tensors assigned to each role from [Qwen2.5-VL-7B-Instruct at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5). Role 4 also downloads [the matching Cloudriver EAGLE checkpoint](https://huggingface.co/Cloudriver/EAGLE-Qwen2.5-VL-7B-Instruct/tree/0efa64d433be6eef45f6f58d253b7657fd52ae8d), verifies its SHA-256, converts the required tensors to FP16 and checks the resulting file. Inference loads the prepared weights locally.
