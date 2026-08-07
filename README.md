<div align="center">

# 🧠 Zero-Shot EEG Visual Classification

**Mapping neural activity into a pretrained semantic space to recognize visual categories never seen during training.**

[![Status](https://img.shields.io/badge/status-research--experimental-orange)]()
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)]()
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)]()
[![Dataset](https://img.shields.io/badge/dataset-THINGS--EEG-6f42c1)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

[Overview](#-overview) • [How It Works](#-how-it-works) • [Architecture](#-model-architecture) • [Dataset](#-dataset) • [Results](#-evaluation) • [Usage](#️-usage) • [Limitations](#️-limitations)

</div>

---

## 📖 Overview

When a person looks at an object, that visual stimulus produces measurable patterns of activity in their EEG signal. This project asks:

> **Can we learn a mapping from raw EEG signals into a pretrained semantic space — well enough to identify visual categories the model has *never* encountered during training?**

Rather than training a conventional classifier with a fixed, closed set of output classes, this framework learns a **category-independent EEG representation** and aligns it with **frozen CLIP text embeddings**. At inference time, classification is performed purely through semantic similarity search over embeddings of *unseen* category names — no class-specific weights required.

| | |
|---|---|
| 🎯 **Task** | Zero-shot EEG → visual category classification |
| 🧬 **Signal** | 63-channel EEG, 1000 Hz, THINGS-EEG dataset |
| 🔗 **Semantic anchor** | Frozen CLIP text encoder |
| 🧪 **Objective** | CLIP-style contrastive alignment |
| 📊 **Held-out categories** | 200 (never seen during EEG encoder training) |

---

## 💡 Key Idea

**Traditional EEG classification** bakes the category set directly into the model:

```
EEG  →  Neural Network  →  Class 1 / Class 2 / ... / Class N
```

This breaks the moment you need to recognize a category the model never trained on.

**This project instead maps EEG into an open semantic space:**

```
EEG  →  Neural Encoder  →  Semantic Embedding  →  Similarity Search  →  Predicted Category
```

```
Prediction = argmax  cosine( EEG_embedding , Text_embedding )
```

Because the classifier has no learned weights tied to specific categories, new categories can be added at test time simply by writing their name — no retraining.

---

## ⚙️ How It Works

### Training — learning to align EEG with language

```mermaid
flowchart LR
    subgraph EEG_Path["EEG Path"]
        A[EEG Trial<br/>Channels × Time] --> B[EEG Encoder]
        B --> C[EEG Embedding]
    end

    subgraph Text_Path["Text Path"]
        D[Category Label] --> E["Prompt:<br/>'a photo of a category'"]
        E --> F[Frozen CLIP<br/>Text Encoder]
        F --> G[Text Embedding]
    end

    C --> H{{Contrastive<br/>Alignment Loss}}
    G --> H
    H -.trains.-> B

    style B fill:#4f46e5,color:#fff
    style F fill:#9ca3af,color:#fff
    style H fill:#f59e0b,color:#fff
```

### Inference — classifying categories the model has never seen

```mermaid
flowchart TD
    A[Unseen EEG Trial] --> B[EEG Encoder<br/>— frozen weights —]
    B --> C[EEG Embedding]

    C --> D{Cosine Similarity}

    T1["'a photo of a dog'"] --> D
    T2["'a photo of a guitar'"] --> D
    T3["'a photo of a bicycle'"] --> D
    T4["'a photo of a ...'"] --> D

    D --> E[Highest Similarity]
    E --> F[✅ Predicted Category]

    style B fill:#4f46e5,color:#fff
    style D fill:#f59e0b,color:#fff
    style F fill:#16a34a,color:#fff
```

**Zero-shot guarantee:**

```
Training Categories  ∩  Test Categories  =  ∅
```

The EEG encoder never sees a single training example from any of the 200 held-out test categories — its only exposure to them is through the frozen CLIP semantic space at inference time.

---

## 🏛️ Model Architecture

### EEG Encoder

Converts multichannel neural activity into a fixed-dimensional embedding that lives in CLIP's semantic space.

```mermaid
flowchart TD
    A["EEG Input<br/>[Channels × Time]"] --> B[Temporal Convolution<br/>captures signal dynamics over time]
    B --> C[Spatial Convolution<br/>captures relationships across electrodes]
    C --> D[Feature Extraction]
    D --> E[Temporal Pooling]
    E --> F[Projection Head]
    F --> G["EEG Embedding<br/>(L2-normalized)"]

    style A fill:#0ea5e9,color:#fff
    style G fill:#16a34a,color:#fff
```

The temporal-spatial design lets the network jointly capture:
- **Temporal patterns** — how the signal evolves after stimulus onset
- **Spatial patterns** — how activity is distributed across the scalp

### CLIP Text Encoder (frozen)

```mermaid
flowchart LR
    A["Category: 'dog'"] --> B["Prompt Template:<br/>'a photo of a dog'"]
    B --> C[Frozen CLIP<br/>Text Encoder]
    C --> D["Text Embedding<br/>(L2-normalized)"]

    style C fill:#9ca3af,color:#fff
    style D fill:#16a34a,color:#fff
```

The text encoder's weights are **never updated** — this is what keeps the semantic space stable and lets it generalize to unseen categories at test time.

### Contrastive Alignment

```mermaid
flowchart TD
    subgraph Batch["Training Batch"]
        E1[EEG₁ · dog] --- E2[EEG₂ · guitar] --- E3[EEG₃ · bicycle]
    end

    Batch --> S[Similarity Matrix<br/>EEG embeddings × Text embeddings]
    S --> P["✓ Positive pairs<br/>(matching EEG–category)"]
    S --> N["✗ Negative pairs<br/>(mismatched EEG–category)"]
    P --> L[Contrastive Loss]
    N --> L
    L -->|pulls together| P
    L -->|pushes apart| N

    style P fill:#16a34a,color:#fff
    style N fill:#dc2626,color:#fff
    style L fill:#f59e0b,color:#fff
```

Both EEG and text embeddings are L2-normalized, so the similarity computation reduces to cosine similarity.

---

## 📊 Dataset

This project uses **[THINGS-EEG](https://www.nature.com/articles/s41597-022-01862-1)** (Gifford et al.) — a large-scale EEG dataset collected while participants viewed natural images.

| Property | Value |
|---|---|
| Participants | 10 |
| EEG Electrodes | 63 |
| Original Sampling Rate | 1000 Hz |
| Training Categories | 1,654 |
| Held-out Test Categories | 200 |
| Stimulus Presentation | Repeated trials per image |

> Test categories are held out **entirely** from EEG encoder training — this is the core zero-shot control of the experiment.

### Preprocessing Pipeline

```mermaid
flowchart LR
    A[Raw EEG] --> B[Data Validation]
    B --> C[Invalid-Value Handling]
    C --> D[Temporal Filtering]
    D --> E[Temporal Window Selection]
    E --> F[Downsampling]
    F --> G["Normalization<br/>(train-set statistics only)"]
    G --> H[Model-Ready EEG Tensor]

    style A fill:#94a3b8,color:#fff
    style H fill:#16a34a,color:#fff
```

Normalization statistics are computed from **training data only**, preventing any information leakage into evaluation.

---

## 🧪 Evaluation

### Metrics
- **Top-1 Accuracy**
- **Top-5 Accuracy**
- Per-subject performance, mean, and standard deviation across subjects
- Random-baseline chance level for reference

### Results

| Subject | Top-1 | Top-5 |
|:---:|---:|---:|
| S01 | — | — |
| S02 | — | — |
| S03 | — | — |
| S04 | — | — |
| S05 | — | — |
| S06 | — | — |
| S07 | — | — |
| S08 | — | — |
| S09 | — | — |
| S10 | — | — |
| **Mean ± SD** | **—** | **—** |

> Populated automatically after running `evaluate.py`.

---

## 🧩 Experimental Controls

| Control | Purpose |
|---|---|
| **No category leakage** | Test categories never appear during EEG encoder training |
| **Frozen semantic space** | CLIP text encoder is never fine-tuned on EEG data |
| **No learned test classifier** | No class-specific output layer exists for unseen categories |
| **Random-label sanity check** | Shuffling EEG–category pairs should collapse accuracy to chance |

These controls distinguish genuine zero-shot semantic alignment from memorization or leakage artifacts.

---

## 🏗️ Project Structure

```
zero-shot-eeg/
│
├── configs/
│   └── baseline.yaml          # Experiment configuration
│
├── models/
│   └── eeg_encoder.py         # Temporal–spatial EEG encoder
│
├── dataset.py                 # THINGS-EEG loading & splits
├── preprocessing.py           # Filtering, windowing, normalization
├── clip_text.py               # Frozen CLIP text embedding utils
├── losses.py                  # Contrastive alignment loss
├── metrics.py                 # Top-1 / Top-5 accuracy, baselines
├── baselines.py                # Random-chance & control experiments
├── train.py                   # Training entry point
├── evaluate.py                # Zero-shot evaluation entry point
├── config.py                  # Config parsing
├── utils.py                   # Shared helpers
│
├── checkpoints/                # Saved model weights
├── results/                    # Evaluation outputs
│
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

```bash
# Clone the repository
git clone <repository-url>
cd zero-shot-eeg

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> For GPU environments, install the PyTorch build matching your CUDA version from [pytorch.org](https://pytorch.org).

---

## ▶️ Usage

### 1. Inspect the dataset
```bash
python dataset.py
```
Verifies dataset structure, subjects, categories, EEG dimensions, and available splits.

### 2. Train
```bash
python train.py --config configs/baseline.yaml
```

### 3. Evaluate (zero-shot)
```bash
python evaluate.py \
    --checkpoint checkpoints/best.pt \
    --config configs/baseline.yaml
```

### 4. Run a specific subject
```bash
python train.py \
    --config configs/baseline.yaml \
    --subject 1
```

---

## 🔁 Reproducibility

Every experiment run logs:

`random seed` · `subject` · `dataset split` · `preprocessing config` · `EEG encoder config` · `CLIP model` · `text prompt` · `learning rate` · `batch size` · `epochs` · `temperature` · `optimizer` · `scheduler`

Checkpoints and evaluation results are saved automatically so experiments can be reproduced and compared over time.

---

## 🔬 Experiments Supported

| Experiment | Description |
|---|---|
| **Prompt comparison** | `"a photo of a {category}"` vs `"a {category}"` vs `"an image of a {category}"` |
| **Encoder capacity** | Smaller vs. larger EEG encoder variants |
| **Temporal windows** | Different portions of the post-stimulus EEG response |
| **Training objectives** | Contrastive alignment vs. alternative embedding losses |
| **Random-label control** | Shuffled EEG–category pairs to verify chance-level collapse |

---

## ⚠️ Limitations

- EEG signals are inherently noisy and low signal-to-noise ratio.
- Neural representations vary considerably across subjects.
- CLIP's semantic space was not designed specifically for EEG data.
- Zero-shot performance is sensitive to the chosen text prompt template.
- Some visual categories have highly similar semantic embeddings, making them hard to separate.
- Results depend heavily on THINGS-EEG's experimental design and stimulus set.

**This model does not "read thoughts."** It learns statistical associations between EEG activity evoked by visual stimuli and a pretrained semantic representation — nothing more.

---

## 🔮 Future Work

- Subject-independent EEG encoders
- Cross-subject alignment techniques
- Temporal attention mechanisms
- Prompt ensembling
- Learned prompt representations
- Stronger EEG foundation models
- Cross-comparison of pretrained vision/language backbones
- Calibration of zero-shot similarity scores

The current implementation deliberately focuses on the **core EEG-to-semantic-space problem** before layering on additional complexity.

---

## 📚 References

- **UMind** — Unified Multitask Network for Zero-Shot M/EEG Visual Decoding. *(Zero-shot classification and category-template similarity formulation.)*
- **Gifford et al.** — *A Large and Rich EEG Dataset for Modeling Human Visual Object Recognition* (THINGS-EEG).
- **Radford et al.** — *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).

---

## 📌 Project Status

🚧 **Research / Experimental**

This version focuses exclusively on:

```
EEG  →  Semantic Alignment  →  Zero-Shot Classification
```

Image retrieval, image reconstruction, and generative components are intentionally out of scope.

---

<div align="center">

## 👤 Author

**Veda Chinta**

*Exploring neural representation learning, zero-shot classification, and multimodal semantic alignment.*

</div>
