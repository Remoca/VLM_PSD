# 四块 Jetson Orin Nano 运行四视角 Qwen2.5-VL

这份说明面向已有 `VLM_PSD` 部署的实验室成员。从 Mac 发起一次请求，四块板各提供一个视角，模型按输入顺序为每个视角指出一个可见物体，并建议一个下一步观察任务。下文先用已验证的 G1 图组跑通一次，再说明怎样换图、查看输出和复现测速。

## 运行布局

目标模型是 FP16 的 Qwen2.5-VL-7B-Instruct。四张 JPEG 在 nano06 汇总，由同一套 ViT 和 merger 逐张编码。四个视角和提示词组成一个上下文，语言模型通过四块板生成一份联合回答。全局层号从 0 开始，两端均含。

| 板子 | 目标模型语言层 | 职责 |
|---|---|---|
| nano06 | 0–3 | 视觉编码、输入词嵌入、第一段语言模型 |
| nano07 | 4–12 | 第二段语言模型 |
| nano11 | 13–21 | 第三段语言模型 |
| nano10 | 22–27 | 最终归一化、输出头、EAGLE-2 草稿主体及 FP16 输入词嵌入副本 |

首个 token 产生后，06 经 Mac 给 10 发送一次联合输入嵌入，用于初始化草稿缓存。nano10 随后用自己的词嵌入和目标模型的共享输出头在板内生成候选。流水线单链 K=2 表示每个草稿块提出两个候选 token，在四板验证已提交块的同时尝试起草后续块。最终写入回答的 token 由目标模型确认。

## 连接与环境

以下命令在校园网内的 **Mac 控制端**、已有项目根目录执行。控制端需要 Python 3 和可用的 SSH 登录。现有项目通过 OnlineDemo 的设备注册表、Gist 和固定主机密钥核对设备。板端使用 `~/VLM_PSD/venv` 和 `~/VLM_PSD/qwen7b` 中已部署的模型分片、worker 与权重。nano10 的 FP16 草稿权重位于 `eagle2_local/`，本切分的 worker 位于各板的 `forward_one_worker/`。

```sh
cd ~/Desktop/VLM_PSD
export VLM_PSD_SPARE_08=11
python3 -B inspect_cluster.py
for board in 06 07 11 10; do python3 -B board.py "$board" hostname; done
```

确认输出依次对应 06、07、11、10。环境变量将第三段映射到实际使用的 nano11。巡检会刷新 Mac 本地的 `results/inventory.json`；IP 变化后重新运行即可。若出现主机密钥不匹配，先核对设备身份。若巡检显示旧 demo 正占用 GPU 或内存，先与运行者协调，再启动回放。

## 跑一次四图推理

在设置好上述环境变量的同一个终端运行。示例把 G1 的四张 JPEG 按清单分给四个 worker，核对 SHA-256，再启动四图推理。进程首次启动需要加载模型。退出 `with` 后控制端会关闭本次 worker。

```sh
PYTHONPATH=qwen7b python3 -B - <<'PY'
import json
from pathlib import Path
from compare_sd import Cluster
from multigroup_sweep import select_views

folder = Path("results/4b-four-views")
group = json.loads((folder / "inputs.json").read_text())["groups"]["G1"]
with Cluster("eagle2-chain4", "4B", pipeline=True, view_count=4,
             draft_last=True, forward_one=True) as cluster:
    select_views(cluster, group, folder / "images")
    result = cluster.run(512, steps=2)

print(result["text"])
print(f'生成 {len(result["ids"])} 个 token，EOS={result["eos"]}')
print(f'首 token {result["ttft_s"]:.2f} 秒，端到端 {result["total_s"]:.2f} 秒')
PY
```

`"eagle2-chain4"` 是代码沿用的单链模式名，实际链长由 `steps=2` 指定。`forward_one=True` 选择 4/9/9/6 切分，`draft_last=True` 将起草循环放在 nano10。512 是生成上限，遇到 EOS 会提前结束。

**换图。** 将四张 JPEG 放在同一目录，按机器人顺序排列。把上面示例的 `group = ...` 替换为以下代码，并将 `select_views` 的第三个参数从 `folder / "images"` 改成 `image_dir`。这只替换本次 worker 内存中的图片。

```python
import hashlib
image_dir = Path("my_views")
names = ["robot06.jpg", "robot07.jpg", "robot11.jpg", "robot10.jpg"]
group = [
    {"name": name, "sha256": hashlib.sha256((image_dir / name).read_bytes()).hexdigest()}
    for name in names
]
```

## 复现性能对照

在项目根目录、已设置 `VLM_PSD_SPARE_08=11` 的终端执行：

```sh
python3 -Bu qwen7b/compare_final_decode.py
```

脚本用 G1–G4 四组图片，分别测无 SD、普通单链 K=2 和流水线单链 K=2。各方法先预热，每次正式生成到 EOS，并逐 token 核对贪心输出。记录保存在 `results/4b-four-views/final-decode-k2.jsonl`。脚本会续跑并跳过已有的成功项；若项目副本已带齐 12 条记录，直接运行会立即结束。需要全新测量时，可在项目的单独工作副本里把该结果文件改名存档，保留 `inputs.json`、`images/` 和作为对照的 `runs.jsonl`。

| 解码方式 | 平均端到端 | 平均首 token | 解码吞吐 | 端到端相对无 SD |
|---|---:|---:|---:|---:|
| 无 SD | 76.75 秒 | 6.56 秒 | 2.13 token/s | 1.000× |
| 普通单链 K=2 | 51.54 秒 | 6.55 秒 | 3.32 token/s | 1.489× |
| 流水线单链 K=2 | **39.87 秒** | **6.37 秒** | **4.46 token/s** | **1.925×** |

2026-11-24 的这批实验使用 16 张图片，每种方法每组各跑一次。流水线相对同 K 普通单链加速 **1.293×**，12 次回放都与同组贪心基线逐 token 一致。端到端从本轮读取已驻留的 JPEG 起计，覆盖传输、视觉、prefill 和解码；模型加载和连接建立在计时之外。解码吞吐按首 token 后的输出总数除以对应的累计时间计算。
