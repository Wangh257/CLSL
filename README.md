<div align="center">

# CLSL

### Contrastive Fringe Phase Learning for Data-Efficient High-Precision Structured Light 3D Reconstruction

**A two-stage contrastive-learning framework for fringe projection profilometry (FPP)**

[Dataset](https://wangh257.github.io/CLSL/Data_Download.html) · [Learning paradigm](#learning-paradigm) · [Method](#method) · [Training](#training) · [Testing](#testing) · [Code map](#code-map)

</div>

<p align="center">
  <img src="images/clsl_pipeline.png" width="100%" alt="CLSL two-stage pipeline">
</p>

CLSL first learns phase-aware fringe representations by contrastively aligning fringe, sine, and cosine features. The learned encoder is then transferred to an encoder-decoder network for dense phase-component regression, phase retrieval, and 3D reconstruction.

## Highlights

- **Data-efficient phase retrieval:** the paper reaches the full-training reference with only **28.6%** of the metal data and **42.9%** of the plaster data.
- **Feature-space supervision:** positive fringe-sine-cosine pairs are aligned with a shared encoder, a 128-D projection head, and three memory banks.
- **Efficient acquisition:** one image at each of four frequencies is used at inference time, i.e. four projected/captured fringe images per reconstruction.
- **High precision:** the reported reconstruction accuracy is approximately **30 µm** for spherical objects and **40 µm** for planar surfaces.
- **Two-stage implementation:** Stage 1 performs contrastive encoder pretraining; Stage 2 transfers the encoder to supervised phase retrieval.

## Learning paradigm

Traditional deep-learning-based structured-light methods usually learn a direct mapping from fringe patterns to phase information with an encoder-decoder network and pixel-wise output supervision. In contrast, contrastive-learning-based structured light first models the physical correspondence between fringe observations and phase-related information in the feature space. This encourages the encoder to learn phase-aware representations before it is used for dense phase prediction.

<p align="center">
  <img src="images/contrastive_vs_predictive.png" width="52%" alt="Deep-learning-based structured light versus contrastive-learning-based structured light">
</p>

<p align="center"><em>Conceptual comparison between predictive deep-learning-based structured light and contrastive-learning-based structured light.</em></p>

## Method

CLSL implements the contrastive structured-light paradigm as a two-stage framework. It treats each fringe observation and its physically corresponding sine/cosine components as positive views of the same sample, and then transfers the learned phase-aware encoder to an encoder-decoder phase retrieval network.

### Stage 1 - Contrastive feature learning

For every object, the data loader builds three four-channel tensors:

- fringe input: `[I_f1, I_f2, I_f3, I_f4]`;
- sine component: `[S_f1, S_f2, S_f3, S_f4]`;
- cosine component: `[C_f1, C_f2, C_f3, C_f4]`.

A shared CNN encoder and three MLP projection branches map them to normalized 128-D embeddings. Three memory banks store one fringe, sine, and cosine embedding per training sample. The implementation optimizes all six directed contrastive classifications:

```text
fringe -> sine      fringe -> cosine
sine   -> fringe    sine   -> cosine
cosine -> fringe    cosine -> sine
```

The matching sample is placed at logit index `0`; other samples act as negatives. Cross-entropy is used when `--softmax` is enabled. The best checkpoint contains the encoder, projection heads, memory banks, optimizer, and training options.

### Stage 2 - Phase retrieval

The Stage 1 encoder initializes an encoder-decoder network with skip connections. The input has four fringe channels and the network predicts eight interleaved phase-component channels:

```text
[S_f1, C_f1, S_f2, C_f2, S_f3, C_f3, S_f4, C_f4]
```

The released Stage 2 trainer minimizes:

```text
L = MAE(pred, GT) + sqrt(MSE(pred, GT))
```

During CLSL transfer (`--train_mode 2`), the code uses an encoder learning rate of `1e-4` and the user-provided learning rate for the decoder. At test time, each wrapped phase is calculated as `-atan2(S, C)`. Multi-frequency phase unwrapping and calibrated phase-to-3D mapping then produce the absolute phase and point cloud described in the paper.

<p align="center">
  <img src="images/system_architecture.png" width="82%" alt="Structured-light acquisition and reconstruction system">
</p>

## Installation

The repository does not currently include a locked environment file. A typical setup is:

```bash
conda create -n clsl python=3.9 -y
conda activate clsl

# Install a PyTorch build compatible with your CUDA environment first.
pip install torch torchvision
pip install numpy scipy h5py pillow tqdm wandb matplotlib opencv-python scikit-image
```

The main experiments were implemented in PyTorch and run on NVIDIA RTX 3090 GPUs. NVIDIA Apex is optional and is only needed when Stage 1 is launched with `--amp`. Weights & Biases is forced to offline/dry-run mode by the training scripts.

## Dataset

Download Scene 1 (metal) and Scene 2 (plaster/gypsum) from the [CLSL dataset page](https://wangh257.github.io/CLSL/Data_Download.html). Each sample must follow this layout:

```text
DATA_ROOT/
├── images_GT/
│   ├── 0001/
│   │   ├── 0001_1.bmp
│   │   ├── 0001_2.bmp
│   │   ├── 0001_3.bmp
│   │   └── 0001_4.bmp
│   └── 0002/
│       └── ...
├── fenzi_GT_mat/
│   ├── 0001-1.mat
│   ├── 0001-2.mat
│   ├── 0001-3.mat
│   └── 0001-4.mat
└── fenmu_GT_mat/
    ├── 0001-1.mat
    ├── 0001-2.mat
    ├── 0001-3.mat
    └── 0001-4.mat
```

`fenzi_GT_mat/*.mat` must contain the key `numerator`, and `fenmu_GT_mat/*.mat` must contain `denominator`. The four suffixes correspond to the four spatial frequencies. Images and component maps must have identical spatial dimensions; the paper uses `544 x 640` single-channel inputs. `BasicDataset(..., img_use_path=...)` can optionally select sample IDs from a NumPy array.

The paper uses an `8:1:1` train/validation/test split and 12-step PSP results as the sine/cosine ground truth.

## Training

Run commands from the repository root. The following examples summarize the main training entries and paper settings; adapt dataset, checkpoint, and output paths to your local environment.

### 1. Train Stage 1

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --dir_img /path/to/DATA_ROOT/images_GT \
  --dir_mask /path/to/DATA_ROOT \
  --model unet \
  --model_path ./checkpoints/stage1 \
  --tb_path ./runs/stage1 \
  --epochs 400 \
  --batch_size 6 \
  --num_workers 4 \
  --learning_rate 0.001 \
  --feat_dim 128 \
  --nce_t 0.07 \
  --nce_m 0.5 \
  --softmax \
  --cos
```

The checkpoint is written to:

```text
checkpoints/stage1/lr_0.001_bsz_6/best_checkpoint.pth
```

Resume Stage 1 with `--resume /path/to/best_checkpoint.pth`. There is no separate prediction test for Stage 1; `get_tsne_feature.py` extracts `features_f.npy`, `features_fenzi.npy`, `features_fenmu.npy`, and `labels.npy` for representation analysis.

### 2. Train Stage 2

Use `PYTHONPATH="$PWD"` so the script inside `E2E/` can import the top-level `models/` and `NCE/` packages.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" python E2E/train.py \
  --dir_img /path/to/DATA_ROOT/images_GT \
  --dir_mask /path/to/DATA_ROOT \
  --model unet \
  --save_model_path ./checkpoints/stage2/clsl \
  --epochs 400 \
  --batch_size 6 \
  --num_workers 4 \
  --learning_rate 0.001 \
  --train_mode 2 \
  --model_encoder_checkpoint ./checkpoints/stage1/lr_0.001_bsz_6/best_checkpoint.pth \
  --model_checkpoint ./checkpoints/stage2/pretrained_model.pth \
  --cos
```

The best validation checkpoint is saved as `checkpoints/stage2/clsl/best_checkpoint.pth`.

Stage 2 supports three experiment modes:

| Mode | Initialization | Optimizer behavior |
|:---:|---|---|
| `0` | Train encoder-decoder from scratch | One Adam parameter group |
| `1` | Load a full encoder-decoder checkpoint | Fine-tune the whole model |
| `2` | Load only the Stage 1 contrastive encoder | Encoder LR `1e-4`; decoder LR `--learning_rate` |

## Testing

Run Stage 2 inference with the same backbone used for training:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" python E2E/test.py \
  --dir_img /path/to/TEST_ROOT/images_GT \
  --dir_mask /path/to/TEST_ROOT \
  --model unet \
  --model_checkpoint ./checkpoints/stage2/clsl/best_checkpoint.pth \
  --save_dir ./outputs/clsl_test
```

The tester reports mean `MAE + RMSE`, MAE, and RMSE, and creates:

```text
outputs/clsl_test/
├── GT/{fenzi,fenmu}/
├── pred/{fenzi,fenmu}/
├── error/{fenzi,fenmu}/
├── each_img/<sample_id>/
│   ├── fenzi_mat/
│   ├── fenmu_mat/
│   └── phase_mat/
└── loss_scatter.png
```

`E2E/cal_phase_error.py` contains utilities for sine, cosine, wrapped-phase, and unwrapped-phase MAE/standard-deviation evaluation. Configure its input and output paths for the experiment being evaluated.

## Paper settings and reported results

| Setting | Value |
|---|---:|
| Input resolution | `544 x 640` |
| Spatial frequencies | `4` |
| Input / output channels | `4 / 8` |
| Projection dimension | `128` |
| Batch size | `6` |
| Epochs | `400` per stage |
| Stage 1 initial LR | `1e-3`, cosine annealing |
| Stage 2 encoder LR | `1e-4` |
| Data split | `8:1:1` |

| Method | Projection images | Scene 1 wrapped / absolute MAE | Scene 2 wrapped / absolute MAE |
|---|:---:|:---:|:---:|
| 6-step PSP | 24 | 0.0282 / 0.0726 | 0.0155 / 0.0083 |
| FTP | 4 | 0.1469 / 1.1010 | 0.1438 / 0.0784 |
| **CLSL** | **4** | **0.0622 / 0.0857** | **0.0323 / 0.0197** |

The full-data CLSL model reduces testing phase error by 10.82% on Scene 1 and 12.05% on Scene 2 relative to training from scratch.

## Code map

| Path | Role |
|---|---|
| `train.py` | Stage 1 training loop, checkpointing, W&B logging, and contrastive objectives |
| `dataset.py` | Stage 1 four-frequency fringe/sine/cosine loader |
| `NCE/NCEAverage.py` | Three memory banks, negative sampling, similarity logits, and momentum updates |
| `NCE/NCECriterion.py` | NCE and softmax cross-entropy criteria |
| `NCE/alias_multinomial.py` | Alias-method sampler used by the memory-bank implementation |
| `NCE/Feature_Class.py` | Earlier/alternative memory-bank implementations kept for experiments |
| `util.py`, `E2E/util.py` | Learning-rate schedules, running averages, and top-k accuracy helpers |
| `models/unet.py` | U-Net encoder, decoder blocks, and Stage 1 projection heads |
| `models/resnet.py` | ResNet encoders and contrastive wrappers |
| `models/alexnet.py` | AlexNet contrastive baseline |
| `models/transformer_unet.py` | Hierarchical transformer encoder-decoder and compatibility aliases |
| `models/LinearModel.py` | Linear classifiers for representation probing |
| `E2E/train.py` | Stage 2 supervised training, validation, transfer modes, and best-checkpoint saving |
| `E2E/test.py` | Stage 2 inference, component visualization, MAT export, and wrapped-phase calculation |
| `E2E/dataset.py` | Stage 2 loader; returns 4 input channels and 8 interleaved target channels |
| `E2E/cal_phase_error.py` | Component, wrapped-phase, and absolute-phase error analysis |
| `get_tsne_feature.py` | Stage 1 embedding export for t-SNE or other visualization tools |
| `phase_losses.py` | Optional gradient, TV, Laplacian, and sine/cosine unit-norm losses; not wired into the main trainer |
| `E2E/LinearProbing.py` | Legacy ImageNet-style linear-probing experiment |
| `E2E/model_size.py` | Parameter-count and serialized-model-size utility plus an experimental trainer copy |
| `E2E/train_on_onemodel.py` | Dataset-size experiment variant of the Stage 2 trainer |
| `tools/*.sh`, `E2E/tools/*.sh` | Historical command presets with machine-specific paths |
| `Data_Download.html` | Static download page for the released datasets |

## Contact

For questions about the dataset or implementation, contact [wangh23@mails.tsinghua.edu.cn](mailto:wangh23@mails.tsinghua.edu.cn).
