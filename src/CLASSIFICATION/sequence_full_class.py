"""
sequence_full_class
===================

Unified module for sequence-based behavioral classification combining data loading
and model classes. This consolidates `CustomDataSequence` (formerly in 
`dataload_ccn_sequence.py`) and `CNN_sequence` (formerly in `cnn_sequence.py`).

The module provides train/validation/test splitting, min-max normalization, and
a fully-connected sequence classifier (note: despite the name, this is not a CNN
but rather a multi-layer feedforward network suitable for fixed-length feature vectors).

Public API
----------
- `CustomDataSequence` : LightningDataModule for sequence classification data
- `CNN_sequence` : LightningModule implementing the feedforward sequence classifier
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.data as data
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from torchmetrics import Accuracy, F1Score, Precision, Recall, ConfusionMatrix
from torchmetrics.classification import MulticlassRecall, MulticlassF1Score
from imblearn.metrics import geometric_mean_score, classification_report_imbalanced
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import pandas as pd

from UTILS.data_creation import iterations

def create_or_load_data_sequence(b, s, preprocessing, filepath, create=False):
    """Create or load the sequence dataset.

    Args:
        b: Behavior annotation structure.
        s: Signal dataframe.
        preprocessing: Preprocessing mode label.
        filepath: CSV path for cached dataset.
        create: If True, regenerate dataset before loading.

    Returns:
        A pandas DataFrame loaded from filepath.
    """
    if create:

        if preprocessing == 'IRLS' or preprocessing == 'MYMETHOD':
            # do not modify original DataFrame in-place
            s = s.rename(columns={
                'zscore': 'zscore_cor',
                'time': 'time_cor'
            })

        data = iterations(b, s, preprocessing=preprocessing)
        data.to_csv(filepath, index=False)
        print("Data processed and saved.")
    data = pd.read_csv(filepath)
    data = data.copy()

    return data

def split(data, test_size=0.4, random_state=42):
    """Create train/val/test splits from the dataset."""
    data.drop(['behavior'], axis=1, inplace=True)

    X = data.drop(['behavior_encoded'], axis=1)
    y = data['behavior_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_test, y_test, test_size=0.5, random_state=random_state, stratify=y_test
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_random_forrest(X_train, y_train, depth):
    """Return configured RandomForest classifier for sequence task."""
    clf = RandomForestClassifier(
        class_weight='balanced',
        min_samples_leaf=5,
        min_samples_split=50,
        n_estimators=200,
        n_jobs=-1,
        oob_score=True,
        random_state=42,
    )
    return clf


def evaluate_model(clf, X_test, y_test):
    """Evaluate fitted classifier and print key multiclass metrics."""
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    accuracy_balanced = balanced_accuracy_score(y_test, y_pred)
    recall_micro = recall_score(y_test, y_pred, average='micro', zero_division=0)
    precision_micro = precision_score(y_test, y_pred, average='micro', zero_division=0)
    f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)

    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)

    gmean = geometric_mean_score(y_test, y_pred, average='multiclass')

    report = classification_report_imbalanced(y_test, y_pred)

    print("Classifier Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {accuracy_balanced:.4f}")
    print(f"Micro Precision: {precision_micro:.4f}")
    print(f"Micro Recall: {recall_micro:.4f}")
    print(f"Micro F1 Score: {f1_micro:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall: {recall_macro:.4f}")
    print(f"Macro F1 Score: {f1_macro:.4f}")
    print(f"G-mean: {gmean:.4f}")
    print(report)

    return y_pred

def cm_plot_random_forest(y_test, y_pred, labels, algorithm, sec):
    """Plot and save confusion matrix for random forest classifier."""
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)
    plt.title(f"{algorithm} Confusion Matrix", fontsize=16)
    plt.tight_layout()
    plt.savefig(f'/app/src/TEST/{algorithm.lower()}_confusion_matrix_{sec}.pdf')
    plt.close()


def check_feature_seperation(X_train_norm, y_train, max_points=500):
    """Visual check for class separability using 2D PCA projection."""
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_norm)

    plt.figure(figsize=(12, 8))
    for label in np.unique(y_train):
        mask = y_train == label
        indices = np.where(mask)[0]

        if len(indices) > max_points:
            sampled_indices = np.random.choice(indices, max_points, replace=False)
        else:
            sampled_indices = indices

        plt.scatter(
            X_pca[sampled_indices, 0],
            X_pca[sampled_indices, 1],
            label=f'Class {label} (n={len(indices)})',
            alpha=0.6,
            s=20,
        )
    plt.legend()
    plt.title('PCA: Feature Space by Class')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.tight_layout()
    plt.savefig('/app/src/TEST/pca_feature_separation.pdf')
    plt.close()


class CustomDataSequence(pl.LightningDataModule):
    """Lightning DataModule for sequence-based classification.
    
    Performs 60/20/20 train/val/test split with stratification and min-max
    normalization. Supports arbitrary feature dimensions.
    
    Args:
        X (pd.DataFrame): feature DataFrame with shape (n_samples, n_features).
        y (pd.Series): labels aligned with X.
        batch_size (int): dataloader batch size.
    """
    def __init__(self, X, y, batch_size=1):
        super().__init__()
        self.X_df = X.copy()
        self.y_df = y.copy()
        self.batch_size = batch_size
        
    
    def setup(self, stage=None):
        """Prepare train/val/test splits with normalization."""
        test_size = 0.4
        random_state = 42

        # Split on data size
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_df, self.y_df, test_size=test_size, random_state=random_state, stratify=self.y_df
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_test, y_test, test_size=0.5, random_state=random_state, stratify=y_test
        )

        total_count = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]

        scaler = MinMaxScaler()
        scaler.set_output(transform="pandas")

        X_train_norm = scaler.fit_transform(X_train)
        X_test_norm  = scaler.transform(X_test)
        X_val_norm   = scaler.transform(X_val)

        X_train = torch.tensor(X_train_norm.values, dtype=torch.float32)
        y_train = torch.tensor(y_train.values, dtype=torch.long)

        X_val = torch.tensor(X_val_norm.values, dtype=torch.float32)
        y_val = torch.tensor(y_val.values, dtype=torch.long)

        X_test = torch.tensor(X_test_norm.values, dtype=torch.float32)
        y_test = torch.tensor(y_test.values, dtype=torch.long)

        self.train_dataset = data.TensorDataset(X_train, y_train)
        self.val_dataset = data.TensorDataset(X_val, y_val)
        self.test_dataset = data.TensorDataset(X_test, y_test)

    def train_dataloader(self):
        """Return training dataloader."""
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=0)
    
    def val_dataloader(self):
        """Return validation dataloader."""
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=0)
    
    def test_dataloader(self):
        """Return test dataloader."""
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=0)

    def plot_labels_distribution(self):
        """Plot and save histogram of label distribution."""
        name = 'overall'
        y_count = self.y_df.value_counts()

        plt.figure(figsize=(10, 6))
        ax = y_count.plot(kind='bar')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_xlabel('')
        ax.set_ylabel('Count')
        ax.set_title(f'Behavior Label Distribution - {name}', pad=20)
        plt.tight_layout()
        plt.savefig(f'/app/src/TEST/behavior_distribution_sequence_{name}.pdf', format='pdf')
        plt.close()


class CNN_sequence(pl.LightningModule):
    """Feedforward sequence classifier for behavioral prediction.
    
    Despite the name "CNN", this is a multi-layer feedforward network
    designed for fixed-length feature vectors (not convolutional).
    It uses LayerNorm and GELU activations.
    
    Args:
        n_features (int): number of input features.
        n_classes (int): number of output classes.
        class_weights (torch.Tensor): per-class loss weighting.
        **hyparams: optional 'lr' learning rate (default: 1e-6).
    """
    def __init__(self, n_features, n_classes, class_weights, **hyparams):
        super().__init__()
        self.register_buffer('class_weights', class_weights)

        self.lr = hyparams.get('lr', 1e-6)

        # DEFINE Architecture parameters
        self.network = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(128, n_classes)
        )

        # Metrics for validation
        self.val_accuracy = Accuracy(task="multiclass", num_classes=n_classes)
        self.val_balanced_accuracy = MulticlassRecall(num_classes=n_classes, average='macro')
        self.val_f1 = MulticlassF1Score(num_classes=n_classes, average='macro')
        
        # Metrics for testing
        self.test_accuracy = Accuracy(task="multiclass", num_classes=n_classes)
        self.test_balanced_accuracy = MulticlassRecall(num_classes=n_classes, average='macro')
        self.test_f1 = MulticlassF1Score(num_classes=n_classes, average='macro')

        self.test_confusion = ConfusionMatrix(task="multiclass", num_classes=n_classes)

    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)

    def training_step(self, batch, batch_idx):
        """Training step with cross-entropy loss."""
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step with metrics logging."""
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights)
        preds = torch.argmax(y_hat, dim=1)

        acc = self.val_accuracy(preds, y)
        balanced_acc = self.val_balanced_accuracy(preds, y)
        f1 = self.val_f1(preds, y)

        self.log('val_loss', loss)
        self.log('val_accuracy', acc)
        self.log('val_balanced_accuracy', balanced_acc)
        self.log('val_f1', f1)
    
    def test_step(self, batch, batch_idx):
        """Test step with confusion matrix computation."""
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights)
        preds = torch.argmax(y_hat, dim=1)

        acc = self.test_accuracy(preds, y)
        balanced_acc = self.test_balanced_accuracy(preds, y)
        f1 = self.test_f1(preds, y)

        self.test_confusion.update(preds, y)
        self.log('test_loss', loss)
        self.log('test_accuracy', acc)
        self.log('test_balanced_accuracy', balanced_acc)
        self.log('test_f1', f1)
    
    def configure_optimizers(self):
        """Configure Adam optimizer."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def on_test_epoch_end(self):
        """Plot confusion matrix at end of testing."""
        cm = self.test_confusion.compute()
        self.plot_confusion_matrix(cm)

    def plot_confusion_matrix(self, cm):
        """Plot and save confusion matrix."""
        fig, ax = plt.subplots(figsize=(12, 10))
        cm_cpu = cm.cpu().numpy()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_cpu)
        disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

        plt.title("Sequence Classifier Confusion Matrix", fontsize=16)
        plt.tight_layout()
        plt.savefig(f'/app/src/TEST/cnn_confusion_matrix_3_class_old_sequence.pdf')
        plt.close()
