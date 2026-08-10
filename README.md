<h1 align="center">Signal Diagnostics</h1>

<p align="center">
  <strong>A unified toolkit for denoising, restoring, augmenting, and diagnosing wheel-set bearing vibration signals</strong>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0+"></a>
  <img src="https://img.shields.io/badge/Workflows-4-236192" alt="Four workflows">
  <img src="https://img.shields.io/badge/Demo%20data-included-2EA44F" alt="Synthetic demo data generator">
</p>

<p align="center">
  <a href="#what-this-project-does">Overview</a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#reference-results">Results</a> •
  <a href="#command-reference">Commands</a>
</p>

---

## What this project does

Signal Diagnostics is a research-oriented Python toolkit for **railway wheel-set bearing vibration analysis**. A single command-line entry point covers four related problems that often appear together in condition monitoring:

| Workflow | Question answered | Main implementations |
| --- | --- | --- |
| **Denoising** | Can the clean vibration structure be recovered from an additive-noise observation? | MRCT, EMD, EWT, DWT, 1D/2D CNN, Transformer, LSTM, GRU |
| **Signal repair** | Can randomly missing samples be reconstructed without losing impulsive fault features? | Transformer-enhanced GAN, CNN-Transformer, CNN, SVR, KNN, linear regression |
| **Data augmentation** | Can realistic class-conditional samples be generated from few observations? | TACGAN, ACGAN, WGAN-GP, CGAN, VAE, ROS, jitter, mixup, Gaussian sampling |
| **Fault diagnosis** | Can bearing states be identified from both waveform and spectrum information? | TransDCC, SVM, KNN, RF, 1D/2D CNN, Transformer, LSTM, GRU |

The default four-state convention is:

```text
Normal → Inner-race fault → Rolling-element fault → Outer-race fault
```

> **Repository scope:** This repository contains the complete model and experiment pipelines plus curated result tables and figures. The archived experimental dataset and trained weights are not redistributed. A deterministic synthetic-data generator is included so every workflow can be checked without private data.

> **Research status:** This project is not associated with a peer-reviewed publication. The included numbers are archived experimental results and should be treated as reference measurements, not external benchmark claims.

## Architecture highlights

### MRCT denoiser

MRCT encodes each 1D signal with wide convolutions, models long-range dependencies with a Transformer encoder, refines features with residual convolution blocks, and predicts a residual correction through a global skip connection. Ablations remove the Transformer, residual stack, or global skip.

### Transformer-enhanced repair GAN

The repair generator uses the same convolution–Transformer–residual backbone to infer randomly missing samples. A conditional discriminator receives both the reconstructed and damaged signal. CNN-only, CNN-Transformer, classical regression, KNN, and SVR alternatives are available, together with missing-ratio sweeps from 0% to 90%.

### TACGAN few-shot augmentation

TACGAN generates class-conditional signals from a support example, latent noise, and a class embedding. Its training objective combines adversarial learning with classification, power-spectrum, autocorrelation, feature-matching, class-center, anchor, and Wasserstein regularization terms. TSTR evaluation trains a classifier on generated data and tests it on held-out real samples.

### TransDCC fault classifier

TransDCC builds parallel **time-domain** and **frequency-domain** token sequences. Transformer encoders model each branch, bidirectional cross-attention exchanges information between them, and the fused representation predicts the bearing state. Time-only, frequency-only, no-cross-attention, and no-Transformer ablations are included.

## Quick start

### 1. Install

```bash
git clone https://github.com/KaysenWB/Signal_Diagnostics.git
cd Signal_Diagnostics

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch will use CUDA when a CUDA device is requested and available. Otherwise, the unified CLI automatically falls back to CPU.

### 2. Generate demonstration signals

```bash
python make_demo_data.py
```

This creates an ignored `raw_data.pkl` file with four deterministic synthetic signal classes and three illustrative operating-speed sections per class. These signals are for software validation only and are not part of the repository.

### 3. Run a short fault-diagnosis check

```bash
python sound_pipeline.py diagnosis \
  --mode benchmark \
  --models CNN1D \
  --device cpu \
  --epoch 1 \
  --raw_root raw_data.pkl
```

### 4. Explore the CLI

```bash
python sound_pipeline.py --help
python sound_pipeline.py diagnosis --help
python sound_pipeline.py denoise --help
python sound_pipeline.py repair --help
python sound_pipeline.py augmentation --help
```

Running `python sound_pipeline.py` without a task prints help and exits without starting a long experiment.

## Data format

The common input is a pickle file containing four continuous one-dimensional arrays:

```python
signals = [normal, inner_race, rolling_element, outer_race]
```

Each array is a continuous vibration signal. Every workflow segments it into non-overlapping windows controlled by `--frag_len` (1024 samples by default). The repository does not redistribute the archived dataset, model weights, or generated `raw_data.pkl` file.

For denoising directly from MATLAB files, provide a directory containing `0_0.mat`, `21_1.mat`, `21_2.mat`, and `21_3.mat`:

```bash
python sound_pipeline.py denoise \
  --mode run \
  --models MRCT \
  --mat_root /path/to/mat/files
```

## Command reference

### Denoising

Train/evaluate the proposed model and compare it with a wavelet baseline:

```bash
python sound_pipeline.py denoise \
  --mode benchmark \
  --models MRCT,dwt \
  --raw_root raw_data.pkl \
  --tar_snr 5 \
  --device cuda:0
```

Model groups:

- `--models shallow`: MRCT, EMD, EWT, DWT
- `--models deep`: MRCT, CNN1d, CNN2d, Transformer, LSTM, GRU
- `--models ablation`: MRCT and three component ablations

### Missing-signal repair

```bash
python sound_pipeline.py repair \
  --mode benchmark \
  --models GAN,CNNTrans,CNN,knn \
  --raw_root raw_data.pkl \
  --miss_r 0.4 \
  --device cuda:0
```

Sweep multiple missing ratios:

```bash
python sound_pipeline.py repair \
  --mode sweep \
  --models shallow \
  --miss_r_values 0.1,0.2,0.3,0.4,0.5 \
  --raw_root raw_data.pkl
```

### Few-shot augmentation

```bash
python sound_pipeline.py augmentation \
  --mode benchmark \
  --models TACGAN,ACGAN,WGAN_GP,CGAN,gauss,vae,ros,jitter,mixup \
  --shots_per_class 8 \
  --raw_root raw_data.pkl \
  --device cuda:0
```

### Fault diagnosis

The `easy` profile uses a random split without added noise. The `challenge` profile uses a temporal split, a separation gap, reduced training coverage, and added signal noise.

```bash
python sound_pipeline.py diagnosis \
  --mode benchmark \
  --models comparison \
  --benchmark_profile challenge \
  --raw_root raw_data.pkl \
  --device cuda:0
```

Multi-seed evaluation:

```bash
python sound_pipeline.py diagnosis \
  --mode benchmark \
  --models TransDCC,Transformer,CNN1D \
  --multi_seed \
  --seed_list 13,42,77,123,3407 \
  --raw_root raw_data.pkl
```

### Cross-speed condition transfer

The transfer script uses two speed sections for training and holds the third out completely for testing, rotating through three target conditions.

```bash
python diagnosis/condition_transfer.py \
  --raw_root raw_data.pkl \
  --models TransDCC,Transformer,CNN1D,svm,knn,rf \
  --device cuda:0
```

### Inference benchmark

```bash
python inference_benchmark.py
```

The benchmark records batch/sample latency, parameter count, and estimated FP32 model size for the four main neural modules.

## Reference results

The complete machine-readable tables and representative figures are kept together in [`results/`](./results). Lower is better for reconstruction/distribution errors; higher is better for SNR and classification metrics.

| Task | Selected model | Archived setting | Selected result |
| --- | --- | --- | ---: |
| Denoising | MRCT | 5 dB noise target | 10.269 dB mean output SNR; 0.0951 NMSE |
| Repair | Transformer-enhanced GAN | 40% random samples missing | 0.0422 NMSE; 13.057 dB SI-SNR |
| Augmentation | TACGAN | 8-shot support per class | 77.78% TSTR accuracy; 73.62% macro F1 |
| Diagnosis | TransDCC | Archived comparison split | 99.05% accuracy; 98.81% macro F1 |
| Cross-speed diagnosis | TransDCC | Mean of three held-out-speed tasks | 99.63% macro F1 |

For the 40% repair setting, the Transformer-enhanced GAN raises reconstructed-signal SNR from **3.542 dB** for the damaged input to **13.771 dB**.

### Denoising

<p align="center">
  <img src="./results/denoise_summary.png" width="92%" alt="Denoising comparison across shallow and deep-learning models">
</p>

### Signal repair

<p align="center">
  <img src="./results/repair_reconstruction.png" width="92%" alt="Time waveform and envelope spectrum before and after signal repair">
</p>

### Few-shot augmentation

<p align="center">
  <img src="./results/augmentation_samples.png" width="92%" alt="Reference and TACGAN-generated vibration samples in time and frequency domains">
</p>

### Fault diagnosis

<p align="center">
  <img src="./results/diagnosis_metrics.png" width="92%" alt="Fault-diagnosis accuracy, F1, precision, and recall comparison">
</p>

### CPU inference profile

The archived CPU benchmark used a batch size of 32. Single-sample latency was 13.828 ms for MRCT, 16.881 ms for the repair generator, 11.981 ms for TransDCC, and 1.227 ms for the TACGAN generator. Rerun the benchmark on your own hardware before making deployment decisions.

<p align="center">
  <img src="./results/inference_latency.png" width="76%" alt="Reference CPU inference latency of the four main modules">
</p>

## Output layout

Generated files stay within each workflow:

```text
<task>/results/result_<model>/
├── model_para.pth          # neural checkpoint, when applicable
├── test_metrics.npy        # task metric vector
├── signals/repaired.npy    # qualitative arrays, task-dependent
└── confusion/embedding...  # diagnosis outputs, task-dependent

<task>/plot/
├── quant.csv               # consolidated metrics
└── *.png                   # comparison and ablation figures
```

Large generated artifacts are excluded by `.gitignore`; curated result CSVs and representative figures are versioned together in `results/`.

## Repository structure

```text
Signal_Diagnostics/
├── sound_pipeline.py              # unified four-task CLI
├── make_demo_data.py              # optional synthetic smoke-test data
├── inference_benchmark.py         # latency and parameter profiling
├── common/                        # shared datasets, metrics, and model blocks
├── denoise/                       # denoising models, trainer, and plots
├── repair/                        # neural/classical repair models and evaluation
├── augmentation/                  # conditional generators, training, and TSTR evaluation
├── diagnosis/                     # classifiers, ablations, and condition transfer
├── results/                       # curated CSV results and figures
└── requirements.txt
```

## Notes on reproducibility

- Use `--seed` for a single deterministic run and `--multi_seed --seed_list ...` for repeated diagnosis experiments.
- `--mode benchmark` trains/evaluates the requested models and then regenerates comparison figures.
- `--mode plot` only reads existing per-model output arrays; it does not train.
- The included figures were generated from the archived `Sounds_zj` experiments. Exact reproduction requires the original dataset and environment.
- Synthetic demo data validate code paths only; their scores are not comparable to the archived results.

## Citation and publication status

There is currently no published paper associated with this repository. If you build on the code, please reference the repository URL and the specific commit used:

```text
KaysenWB, Signal_Diagnostics, https://github.com/KaysenWB/Signal_Diagnostics
```
