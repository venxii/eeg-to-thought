from __future__ import annotations

import torch
import torch.nn.functional as F


def multi_positive_contrastive_loss(eeg_embeddings: torch.Tensor, text_embeddings: torch.Tensor, labels: torch.Tensor, temperature: torch.Tensor | float) -> torch.Tensor:
    """Contrast EEG trials against one text embedding per category in the batch.

    Repeated EEG trials from the same category share the same target column,
    so same-category repetitions are not accidentally used as negatives.
    The second term asks each category text vector to retrieve any matching
    EEG trial in the batch via a multi-positive log-sum-exp target.
    """
    unique_labels, inverse = torch.unique(labels, sorted=True, return_inverse=True)
    batch_text = text_embeddings[unique_labels]
    logits = eeg_embeddings @ batch_text.T / temperature
    eeg_to_text = F.cross_entropy(logits, inverse)

    text_to_eeg_logits = logits.T
    log_probs = F.log_softmax(text_to_eeg_logits, dim=1)
    positives = unique_labels[:, None].eq(labels[None, :])
    positive_log_probs = torch.logsumexp(log_probs.masked_fill(~positives, float("-inf")), dim=1)
    text_to_eeg = -positive_log_probs.mean()
    return 0.5 * (eeg_to_text + text_to_eeg)


def embedding_regression_loss(eeg_embeddings: torch.Tensor, text_embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    targets = text_embeddings[labels]
    return 1.0 - (eeg_embeddings * targets).sum(dim=-1).mean()
