# Text-Only Zero-Shot EEG Visual Classification

This project implements the simplified UMind-style research question:

```text
EEG trial -> EEG encoder -> CLIP text semantic space -> cosine similarity -> category prediction
```

It is deliberately text-only. It does not use CLIP image embeddings, image retrieval, reconstruction, diffusion models, FAISS, captioning, or a supervised class head.

## Three Phases

### Phase 1: Inspect The Dataset

The code expects the THINGS-EEG download under `things-eeg/`. In this checkout the EEG `.pt` files are Git LFS pointers until the real payloads are pulled:

```bash
git -C things-eeg lfs pull
```

Then run:

```bash
python inspect_dataset.py --config configs/baseline.yaml
```

The inspection records the actual subject files, trial counts, channel count, time points, category counts, label counts, repetition estimates, NaN status, preprocessing configuration, and the category-level zero-shot assertion:

```python
assert set(train_categories).isdisjoint(set(test_categories))
```

The category folders in this download are:

```text
things-eeg/Image_set_Resize/train_images  -> 1654 categories
things-eeg/Image_set_Resize/test_images   -> 200 categories
```

### Phase 2: Train

Install dependencies in an environment with PyTorch:

```bash
pip install -r requirements.txt
```

Run one subject:

```bash
python train.py --config configs/baseline.yaml --subject sub-01
```

Run all ten subjects:

```bash
python train.py --config configs/baseline.yaml
```

For each subject, the training EEG trials are mapped through an EEGNet-style temporal-spatial CNN into the frozen CLIP text embedding dimension. Category prompts use:

```text
a photo of a {category}
```

The CLIP text encoder is frozen. Only the EEG encoder, projection head, and optional temperature parameter are trained. There is no classifier whose output dimension equals the number of categories.

### Phase 3: Evaluate

Evaluation embeds unseen test EEG trials and compares them to unseen test category prompts:

```text
similarity = normalized_eeg_embedding @ normalized_test_text_embedding.T
prediction = similarity.argmax(dim=-1)
```

Outputs are saved under `results/baseline/`:

```text
config.json
cache/train_text.pt
cache/test_text.pt
sub-XX/best_model.pt
sub-XX/history.json
sub-XX/preprocessing.json
sub-XX/test_predictions.pt
sub-XX/test_metrics.json
per_subject_metrics.csv
summary_metrics.json
dataset_inspection.json
```

Primary metrics are Top-1 and Top-5 accuracy. The report also includes chance levels, random-baseline Top-1/Top-5, per-subject metrics, and mean/std across subjects.

## Why This Is Zero-Shot

Training uses EEG trials from the THINGS training categories and their CLIP text embeddings. Testing uses EEG trials from the THINGS test categories and their CLIP text embeddings. The train and test category names are asserted to have zero overlap before inspection or training begins.

The model can classify unseen categories because candidate labels are represented by frozen CLIP text embeddings, not by learned class-specific weights.

## Model

The encoder follows an EEGNet-style layout:

```text
[batch, 1, channels, time]
-> temporal convolution
-> batch norm
-> depthwise spatial convolution across channels
-> batch norm + ELU + temporal pooling
-> separable temporal convolution
-> temporal pooling
-> global average pooling
-> MLP projection
-> normalized CLIP-dimension EEG embedding
```

The default is small and conservative. `configs/baseline.yaml` exposes switches for prompt template, contrastive versus regression loss, encoder size, temporal window, temperature, AMP, scheduler, early stopping, and random-label sanity checks.

## Preprocessing

The downloaded files are already named `Preprocessed_data_250Hz_whiten`, so the default configuration treats them as 250 Hz preprocessed EEG. The code still applies a separated pipeline:

```text
float conversion
NaN/Inf handling
optional baseline correction
temporal windowing
optional downsampling
train-only channel/time z-scoring
```

Normalization statistics are fit only on the subject's training EEG indices used for optimization, then reused for validation and test.

## Limitations

EEG is noisy, varies across subjects, and may contain limited semantic signal at the single-trial level. Results depend on CLIP's semantic text space, prompt wording, the THINGS category split, and the quality of the provided preprocessing. Validation categories are selected only from the training category pool; test categories remain untouched until final evaluation.
