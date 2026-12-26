<div align="center">
<h1>Action-Conditioned Robot World Model</h1>
<h4>Predicting Future Robot Videos from a Single Image and an Action Sequence</h4>

<a href="https://gxonu.github.io/">Geonwoo Kim</a>, &nbsp;Sanghyeok Lee, &nbsp;Jihye Kang
<br/>
<sub>Team 최후의 18시간 (The Last 18 Hours)</sub>

<h3>🏆 2nd Place (Top Excellence Award), Graduate Division<br/>2026 Inha AI Challenge</h3>

[![Challenge](https://img.shields.io/badge/DACON-Challenge-1f6feb.svg)](https://dacon.io/competitions/official/236736/overview/description)
[![Base Model](https://img.shields.io/badge/Base_Model-Cosmos--Predict2.5--2B-76b900.svg)](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
[![Slides](https://img.shields.io/badge/Slides-PDF-b31b1b.svg)](presentation/slides.pdf)
[![한국어](https://img.shields.io/badge/README-한국어-6b7280.svg)](README.ko.md)

</div>

<p align="center">
  <img src="assets/qualitative.gif" width="92%" alt="Ground truth, official baseline, and our generated videos">
  <br>
  <sub>Train hold-out clips, since the evaluation ground truth is private. Ours is shown before background restoration. <a href="assets/qualitative.mp4">Full-quality video</a></sub>
</p>

## About

Given **one robot image** (640×480) and a **sequence of upcoming actions** (16 steps × 6 joints), our model generates the **16 future frames** in which the robot carries out those actions. It adapts NVIDIA's action-conditioned Cosmos-Predict2.5-2B with lightweight LoRA, uses a latent inverse dynamics model (IDM) to keep the motion faithful to the input actions, and restores the static background from the first frame. The final submission improves the public score by **66.1%** over the official baseline.

<p align="center"><img src="assets/pipeline-overview.png" width="100%" alt="Inference pipeline"></p>

## 🚀 Code Release

- ✅ Inference code
- ✅ Training code
- ✅ [Model weights](https://github.com/gxonu/Worldmodel-AI-Challenge/releases/tag/v1.0)

## 📊 Results

| Method | Public ↓ | Private ↓ | Action ↓ | DINO + Video ↓ |
|---|---:|---:|---:|---:|
| Official baseline (diffusion) | 0.51708 | - | 0.5792 | 0.951 |
| Static video (first frame repeated) | 0.30321 | - | 0.4287 | 0.439 |
| Cosmos + LoRA (Stage 1) | 0.22053 | - | - | - |
| **Ours (Stage 2 + soup + background restoration)** | **0.17533** | **0.19226** | - | - |

`Score = 0.3 × DINO + 0.3 × Video (R3D) + 0.4 × Action MAE`, lower is better. DINO + Video values are derived from the score formula.

## 💡 Key Idea

Before training, we analyzed the metric and found that **a static video, the first frame repeated 16 times, beats the official baseline** (0.303 vs. 0.517). The baseline corrupts the scene while generating motion and loses the appearance terms, which make up 60% of the score. This set our design:

| Observation | Design choice |
|---|---|
| A corrupted appearance costs up to 60% of the score | **Preserve appearance**: restore the background outside the moving region from the first frame |
| Training from scratch cannot match the visual quality | **Reuse a pretrained prior**: freeze the backbone, train only LoRA and the action embedder |
| A static video is capped on the action term (40%) | **Strengthen action fidelity**: penalize the gap between the input actions and those read back by our own IDM |

## 🧩 Architecture

The base model is **Cosmos-Predict2.5-2B** (action-conditioned). All 28 DiT blocks stay frozen. We train only **LoRA (r = 32)** on the attention and MLP layers and the **action embedder**, 113.4M parameters in total.

<p align="center"><img src="assets/architecture.png" width="100%" alt="Model architecture"></p>

The 16×6 action sequence is split into chunks of 4 steps. Two MLPs map each chunk to a **time condition (2048D)** and an **AdaLN condition (6144D)**, which are injected into the DiT.

## 🏋️ Training

<p align="center"><img src="assets/training.png" width="100%" alt="Training stages and Stage 2 objective"></p>

| Stage | Data | Setting | Steps |
|---|---|---|---|
| **Stage 1**, base training | 104,368 clips, stride 8 | LoRA + action embedder | 0 → 4,375 |
| **Latent IDM**, action reader | Train video latents + ground-truth actions | Frozen after training | Separate |
| **Stage 2**, action fidelity | 203,165 clips, stride 4 | + IDM loss on 30% of steps | 4,375 → 25,000 |
| **Model soup** | 4 Stage 2 checkpoints | Average of 23,125 / 23,750 / 24,375 / 25,000 | Final weights |

- Total loss = flow matching loss + λ × IDM action loss, with λ = 0.3. **Validation loss drops from 0.130 to 0.104.**
- Peak memory is **73.9 GB** (limit 96 GB) and total training takes about 12 hours (limit 4 days).

## 🎥 Inference and Post-processing

All 216 evaluation samples use **one fixed setting**: 30 steps, seed 7, auto-guidance 0.6. After generation, the **given actions alone** decide whether to restore the background:

- **Mean shoulder-lift angle > 45°**: keep only the moving region and restore the rest from the first frame
- **Otherwise**: keep the generated video as is

The motion mask is the pixel difference between the generated video and the first frame. Routing never uses sample IDs, ground-truth videos, other samples, or scorer features, and the official kit is used only for CSV conversion. The full run takes **27 minutes for 216 samples** (limit 1 hour).

## 🛠️ Environment Setup

Tested on Ubuntu 22.04, Python 3.10, and PyTorch 2.7.0+cu128.

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.5.git pretrained/cosmos-predict2.5
git -C pretrained/cosmos-predict2.5 checkout a2c298b0a3df3778b973fe65e9e58877b292d8a7
cd pretrained/cosmos-predict2.5 && uv sync --python 3.10 --extra cu128
uv pip install --python .venv/bin/python -r ../../requirements_train_infer.txt && cd ../..
```

The official CSV kit runs in a separate Python 3.12 environment to avoid conflicts. See `requirements_scoring_kit.txt`.

## 📥 Data and Weights

Place the original contents of the challenge `open.zip` in `data/` and `submission_kit/`, then download three public checkpoints from Hugging Face:

```bash
hf download nvidia/Cosmos-Predict2.5-2B \
  tokenizer.pth \
  robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt \
  robot/action-cond/cr1_empty_string_text_embeddings.pt \
  --local-dir pretrained/checkpoints
```

Then download our trained weights (465 MB) from the [v1.0 release](https://github.com/gxonu/Worldmodel-AI-Challenge/releases/tag/v1.0):

```bash
wget -P weights https://github.com/gxonu/Worldmodel-AI-Challenge/releases/download/v1.0/v014_stride4_200k_soup.pt
```

See [`weights/README.md`](weights/README.md) for all released files.

## 🚀 Quick Start

**Reproduce the submission**

```bash
pretrained/cosmos-predict2.5/.venv/bin/python inference.py --weight-mode packaged --gpu 0
# → outputs/final/submission_features.csv
```

**Train from scratch** (preprocessing → Stage 1 → IDM → Stage 2 → soup)

```bash
pretrained/cosmos-predict2.5/.venv/bin/python train.py \
  --train-root data/train --checkpoint-root pretrained/checkpoints \
  --work-root work --gpu 0 --stage all
```

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the full procedure (in Korean).

<details>
<summary><b>Repository structure</b></summary>

```
├── train.py / inference.py / preprocess.py   # Single-GPU entry points
├── code/
│   ├── preprocess/     # Index, VAE latent pre-encoding, stride manifests
│   ├── train/          # LoRA training, IDM training, model soup
│   └── inference/      # Video generation, action-routed post-processing, submission checks
├── configs/            # Fixed training and inference settings
├── logs/               # Stage 1 and Stage 2 training logs
├── assets/             # Figures and qualitative results
├── presentation/       # Slides
└── docs/REPRODUCE.md   # Detailed reproduction steps
```

</details>

<details>
<summary><b>Where each figure component lives in the code</b></summary>

| Component | Implementation |
|---|---|
| Condition frame and actions | `code/train/so100_dataset.py` (training clips), `code/preprocess/build_index.py` and `rebuild_latent_manifest.py` (stride 8/4 windows) |
| VAE latent pre-encoding | `code/preprocess/precompute_latents.py` |
| Cosmos DiT × 28 | `build_dit()` in `code/train/load_dit.py` (`ActionChunkConditionedMinimalV1LVGDiT`) |
| Time and AdaLN conditions | `use_adaln_lora=True` in `load_dit.py` |
| Action embedder (two MLPs) | Cosmos `action_embedder`, unfrozen in `train_lora.py`. The first layer (fc1) is re-initialized because the input size differs |
| LoRA r = 32 | `LoraConfig(target_modules=[q_proj, k_proj, v_proj, output_proj, layer1, layer2])` in `train_lora.py` |
| Frozen base weights | `train_lora.py` trains only LoRA and the action-conditioning parameters |
| Stage 1 and Stage 2 loop | `code/train/train_lora.py`, flow matching loss (`rf_loss`) |
| Latent IDM | `LatentIDM2` in `code/train/train_latent_idm2.py` |
| IDM loss | `train_lora.py`, `aux_l1 = \|IDM(x̂₀) − action\|` with `AUX=1`, `W_AUX=0.3`, `P_AUX=0.3` |
| Model soup | `code/train/make_soup.py` |
| Video generation | `code/inference/generate_eval.py`, settings in `configs/inference_config.json` |
| Background restoration | `use_anchor()` and `background_anchor()` in `code/inference/postprocess.py` |
| CSV conversion and checks | `inference.py` (calls the kit), `code/inference/verify_submission.py` |

`code/train/action_token_dit.py` (`ATOK=1`) and `code/train/unified_losses.py` (`UNIFIED_V2=1`) are experimental variants. They are off by default and **not used in the final submission**.

</details>

## 🔭 Limitations and Future Work

- **Post-processing threshold**: 45° was chosen by comparing submissions. It should be selected on a separate validation set.
- **Visual quality**: blur and artifacts remain, and object shapes and robot joints are not fully stable across frames.
- **Fixed inference**: we generate one candidate with 30 steps. Fewer steps, distillation, and multi-candidate selection are left to explore.
- **Model capacity**: larger backbones and structures for stronger temporal consistency remain to be tested.

## 🙏 Acknowledgements

Built on [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) by NVIDIA. Our training recipe started from the public [inha_chall_2026](https://github.com/lexxsh/inha_chall_2026) solution. We reused only its code and recipe, and trained our own LoRA weights on the challenge data.

## 📄 License

The trained weights are derivatives of NVIDIA Cosmos-Predict2.5-2B. See [`LICENSES/NVIDIA_OPEN_MODEL_LICENSE.txt`](LICENSES/NVIDIA_OPEN_MODEL_LICENSE.txt) for redistribution terms.

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Built on NVIDIA Cosmos.
