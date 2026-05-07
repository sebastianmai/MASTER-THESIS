"""Shared data loading and class-weight helpers for CNN pipelines.

This module provides small utility functions used by single-point,
sequence-based, and predictive classification workflows.
"""

import pandas as pd
import torch
from collections import Counter



def class_weights_calc(data_module, y):
    """Compute normalized inverse-frequency class weights for 3 classes.

    Args:
        data_module: Lightning DataModule with train_dataloader.
        y: Unused; kept for compatibility with existing call sites.

    Returns:
        torch.FloatTensor of shape (3,) with normalized class weights.
    """
    labels = []
    for batch in data_module.train_dataloader():
        _, y = batch
        labels.extend(y[y != -1].flatten().tolist())
    counts = Counter(labels)
    total_count = sum(counts.values())
    class_weights = torch.tensor([total_count / counts[i] for i in range(3)], dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * 3
    
    return class_weights

def class_weights_predictive(data_module, y):
    """Compute normalized inverse-frequency class weights for predictive tasks.

    Args:
        data_module: Unused; kept for compatibility with existing call sites.
        y: Label vector used to compute class frequencies.

    Returns:
        torch.FloatTensor with one weight per class label in y.
    """
    counts = y.value_counts()
    total_count = len(y)

    class_labels = sorted(counts.index.tolist())
    class_weights = torch.tensor([total_count / counts[i] for i in class_labels], dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * len(class_labels)

    return class_weights