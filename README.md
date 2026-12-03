<h1 align="center">Stable3R</h1>

<h3 align="center">Streaming 3D Reconstruction with Stable Geometric References</h3>

<p align="center"><strong>NeurIPS 2026</strong></p>

<p align="center">
  <a href="https://venite-xjc.github.io/">Jincheng Xiong</a><sup>1,2&#42;</sup>, <a href="https://runnerhdh.github.io/">Jiarong Han</a><sup>2&#42;</sup>, <a href="https://scholar.google.com/citations?user=ecj7OQwAAAAJ&amp;hl=zh-CN&amp;oi=ao">Hang Zhang</a><sup>2</sup>, <a href="https://scholar.google.com/citations?hl=zh-CN&amp;user=JGi4S0EAAAAJ">Mu Xu</a><sup>2</sup>, <a href="https://qianmingduowan.github.io/">Ming Qian</a><sup>2†</sup><br>
  <sup>1</sup>Zhejiang University · <sup>2</sup>AMAP, Alibaba<br>
  <sup>&#42;</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://venite-xjc.github.io/Stable3R-page/"><img src="https://img.shields.io/badge/Project-Website-B9732F?style=flat&amp;logo=githubpages&amp;logoColor=white" alt="Project Website"></a>
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/154907"><img src="https://img.shields.io/badge/NeurIPS-2026-5B6F9A?style=flat" alt="NeurIPS 2026"></a>
  <a href="https://www.alphaxiv.org/abs/2612.stable3r"><img src="https://img.shields.io/badge/alphaXiv-Paper-5B4BC4?style=flat" alt="Stable3R paper on alphaXiv"></a>
  <a href="https://openreview.net/forum?id=A2C5edhRjI#discussion"><img src="https://img.shields.io/badge/OpenReview-Discussion-8C1B13?style=flat" alt="Stable3R discussion on OpenReview"></a>
  <a href="https://huggingface.co/venite/Stable3R"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-D69A30?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face Weights"></a>
  <a href="https://arxiv.org/abs/2611.41722"><img src="https://img.shields.io/badge/arXiv-2611.41722-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Stable3R paper on arXiv"></a>
</p>

![Qualitative comparison of Stable3R with CUT3R, TTT3R, StreamVGGT, and LongStream](assets/reconstruction-comparison.webp)

*Sparse and mid-length 3D reconstruction comparisons.*

Stable3R is a streaming framework based on causal attention that incorporates lookahead attention to enable optimization of historical caches. It also adopts Pi3’s permutation-equivariant architecture and prefix-relative pose supervision to mitigate first-frame dependency, substantially improving streaming reconstruction quality. In this repository, we provide inference code, the Triton operator for lookahead attention, and an evaluation framework.

## Installation

Use **Linux, Python 3.11, an NVIDIA GPU with BF16 support, and CUDA**.
The reference setup uses PyTorch 2.6.0 / CUDA 12.4. The package supports
Python 3.10–3.12.

```bash
conda create -n stable3r python=3.11 -y
conda activate stable3r
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[pose]'
```

Run commands below from the repository root. Compile the
included CUDA RoPE extension with a matching CUDA toolkit (`8.0` below is A100;
replace it with your GPU's architecture):

```bash
cd pi3/models/curope
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 python setup.py build_ext --inplace
cd ../../..
stable3r doctor --require-cuda-rope
```

Stable3R supports a PyTorch reference backend and optimized Triton attention
kernels. Install the Triton backend with `pip install -e '.[triton]'`.

## Download the checkpoint

Pretrained weights: [venite/Stable3R](https://huggingface.co/venite/Stable3R).

```bash
hf auth login
stable3r download-weights --output weights/Stable3R
stable3r doctor --weights weights/Stable3R --require-cuda-rope
```

## Quick inference

Put RGB images in a folder, with zero-padded filenames in temporal order:

```bash
stable3r infer --images /path/to/rgb_frames \
  --weights weights/Stable3R --output outputs/demo \
  --backend reference --memory full
```

The demo processes the RGB sequence in filename order and exports:

- `reconstruction.ply`: colored point cloud, openable in CloudCompare/MeshLab.
- `reconstruction.npz`: point maps and camera-to-world poses.
- `manifest.json`: frame order and inference settings.

Full-memory inference retains the complete frame history. For a compact
frame-level cache, use 16 middle frames and 4 sparse anchors:

```bash
stable3r infer --images /path/to/rgb_frames \
  --weights weights/Stable3R --output outputs/demo_bounded \
  --memory bounded --mid-mem 16 --sparse-mem 4
```

For video input, extract the frames with FFmpeg:

```bash
mkdir -p frames
ffmpeg -i input.mp4 -fps_mode passthrough frames/%08d.png
```

## Benchmark evaluation

Copy the example configuration, then set the dataset roots and
`models.stable3r.weights` to your local paths:

```bash
cp configs/local.example.yaml configs/local.yaml
```

Set each configuration key to the corresponding root directory below.
Keep the original frame numbers and timestamps; `...` denotes additional files or scenes.

**7-Scenes** — `datasets.7scenes`

```text
7scenes/
├── chess/
│   ├── TestSplit.txt
│   ├── seq-03/
│   │   ├── frame-000000.color.png
│   │   ├── frame-000000.depth.proj.png
│   │   ├── frame-000000.pose.txt
│   │   └── ...
│   └── ...
└── ...
```

**NRGBD** — `datasets.nrgbd`

```text
neural_rgbd/
├── breakfast_room/
│   ├── images/
│   │   ├── img0.png
│   │   ├── img1.png
│   │   └── ...
│   ├── depth/
│   │   ├── depth0.png
│   │   ├── depth1.png
│   │   └── ...
│   └── poses.txt
└── ...
```

**TUM-dynamics** — `datasets.tum-dynamics` and `pose_datasets.tum`

```text
tum/
├── rgbd_dataset_freiburg3_walking_xyz/
│   ├── rgb_90/
│   │   ├── 1341846313.553992.png
│   │   └── ...
│   ├── depth/
│   │   ├── 1341846313.552123.png
│   │   └── ...
│   ├── depth.txt
│   └── groundtruth_90.txt
└── ...
```

`depth.txt` lists depth timestamps and paths relative to the sequence directory.
Reconstruction uses RGB, depth, and poses; pose evaluation uses `rgb_90/` and `groundtruth_90.txt`.

**Sintel** — `pose_datasets.sintel` points to `training/`

```text
training/
├── final/
│   ├── alley_2/
│   │   ├── frame_0001.png
│   │   ├── frame_0002.png
│   │   └── ...
│   └── ...
└── camdata_left/
    ├── alley_2/
    │   ├── frame_0001.cam
    │   ├── frame_0002.cam
    │   └── ...
    └── ...
```

**ScanNet pose** — `pose_datasets.scannet`

```text
scannetv2/
├── scene0707_00/
│   ├── color_90/
│   │   ├── 000000.jpg
│   │   └── ...
│   └── pose_90.txt
└── ...
```

### 3D reconstruction

```bash
stable3r evaluate --config configs/local.yaml --model stable3r \
  --protocol paper/mid --datasets nrgbd --output outputs/benchmark
```

Dataset names are `7scenes`, `nrgbd`, and `tum-dynamics`; pass a comma-separated
list to evaluate multiple datasets. Select `paper/sparse`, `paper/mid`, or
`paper/long` for the corresponding reconstruction preset. Sampling, memory,
and alignment settings are defined in the protocol YAML files under `configs/protocols/`.
Results include accuracy, completeness, and normal consistency, each with
mean and median statistics.

### Camera pose estimation

```bash
stable3r evaluate --config configs/local.yaml --model stable3r \
  --protocol paper/pose --datasets sintel,tum,scannet --output outputs/benchmark
```

Pose evaluation reports ATE (m), RPE translation (m), and RPE rotation (degrees).
Each run saves per-scene metrics and a dataset-level `summary.json` under
`outputs/benchmark/stable3r/<protocol>/<dataset>/`.
For example, the reconstruction command above writes
`outputs/benchmark/stable3r/mid/nrgbd/summary.json`.
Add `--resume` to the same command to continue a run and reuse completed scenes.

## Repository layout

```text
stable3r/          # public API, CLI, model adapters and evaluators
  models/stable3r.py  # Stable3R model and lookahead attention
pi3/              # required model backbone, heads and CUDA RoPE
castle/           # optional optimized attention kernels
configs/          # dataset paths and evaluation protocols
```

## Citation

```bibtex
@inproceedings{
xiong2026stabler,
title={Stable3R: Streaming 3D Reconstruction with Stable Geometric References},
author={Jincheng Xiong and Jiarong Han and Hang Zhang and Mu Xu and Ming Qian},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=A2C5edhRjI}
}
```

## Acknowledgements and license

We thank Pi3, DINOv2, CASTLE, CUT3R/DUSt3R, and StreamVGGT.
See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for license information and attribution.
