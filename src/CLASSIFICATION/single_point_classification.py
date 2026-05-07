"""
single_point_classification
===========================

Utilities, dataset code, and model classes for single-point behavioral
classification using a 1D CNN. This module consolidates data preparation
helpers (formerly in `nn_processing.py`), a Lightning `DataModule` for
single-point inputs, and the CNN model used for training and evaluation.

Public API
- data_set_creation_single(signal_data, behavior_data, preprocessing='original')
- remove_duplicated_behaviors(behavior_data), get_behavior_label(t, data)
- `CustomData` : LightningDataModule that produces train/val/test loaders
- `CNN` : LightningModule implementing the 1D CNN classifier
- `ResidualBlock` : CNN residual building block

"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.data as data
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics import Accuracy, F1Score, Precision, Recall, ConfusionMatrix
from torchmetrics.classification import MulticlassRecall, MulticlassF1Score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from UTILS.data_creation import remove_duplicated_behaviors


def get_behavior_label(t, data):
    """Return the behavior label at time `t` from annotated intervals.

    Args:
        t: timestamp (numeric)
        data: dict with 'Start' and 'End' lists per behavior

    Returns:
        behavior string if found, otherwise 'base'.
    """
    start_data = data['Start']
    end_data = data['End']

    for b in start_data.keys():
        starts = start_data[b]
        ends = end_data[b]

        for s, e in zip(starts, ends):
            if s <= t <= e:
                return b
    return 'base'

def data_set_creation_single(signal_data, behavior_data, preprocessing='original'):
    """Create a flattened single-point dataset from raw signals and annotations.

    This function iterates experiments/rat identifiers in `signal_data`,
    maps timestamps to behavior labels using `behavior_data`, and returns a
    DataFrame with columns ['experiment','rat','time','zscore_cor','behavior',
    'behavior_encoded'] (labels encoded).

    Args:
        signal_data: DataFrame containing per-experiment signal arrays
        behavior_data: nested annotation dict
        preprocessing: 'original'|'IRLS'|'MYMETHOD' — determines column handling

    Returns:
        pandas.DataFrame with encoded behavior labels and signal values.
    """

    remove_duplicated_behaviors(behavior_data)

    if preprocessing == 'MYMETHOD' or preprocessing == 'IRLS':
        signal_data = signal_data.drop(['blue', 'uv', 'dFF'], axis=1)
        signal_data.rename(columns={
                    'zscore': 'zscore_cor',
                    'time': 'time_cor'
                }, inplace=True)
    else:
        signal_data = signal_data.drop(['blue', 'uv', 'dFF', 'zscore', 'time', 'blue_cor', 'uv_cor', 'dFF_cor'], axis=1)
    
    result = pd.DataFrame()

    for experiment, rat in zip(signal_data['experiment_name'], signal_data['rat_identifier']):
        if 'GFP' in experiment:
            continue
        
        print(f"Processing EXPERIMENT: {experiment}, RAT: {rat}")
        print("-----------------------------------------")
        

        cop = experiment.split('_')[4]
        rat_identifier = rat

        try:
            b_d = behavior_data[cop][rat_identifier]
        except KeyError:
            print(f"Warning: COP {cop} not found in behavior data. Skipping.")
            continue

        mask = (signal_data['experiment_name'] == experiment) & (signal_data['rat_identifier'] == rat)
        data = signal_data[mask]
        zscore = data['zscore_cor'].iloc[0]
        time = data['time_cor'].iloc[0]

        max_len = max(len(zscore), len(time))

        zscore = zscore[:max_len]
        time = time[:max_len]
        times = []
        zscores = []
        behaviors = []

        for idx in range(len(time)):
            t = time[idx]
            times.append(t)
            zscores.append(zscore[idx])
            behaviors.append(get_behavior_label(t, b_d))

        df = pd.DataFrame({'experiment': experiment, 'rat': rat, 'time': times, 'zscore_cor': zscores, 'behavior': behaviors})
        result = pd.concat([result, df], ignore_index=True)

    le = LabelEncoder()
    result['behavior_encoded'] = le.fit_transform(result['behavior'])   

    # produce diagnostic class-distribution plot
    counts = result['behavior'].value_counts().sort_values(ascending=False)
    labels = counts.index  # already string labels

    fig, ax = plt.subplots(figsize=(14, 13))
    bars = ax.bar(range(len(labels)), counts.values)

    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.01,
            f'n={count}',
            ha='center', va='bottom', fontsize=14, rotation=45
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        [f'{label}\n(class {le.transform([label])[0]})' for label in labels],
        rotation=45, ha='right', fontsize=14
    )
    ax.set_ylim(0, max(counts.values) * 1.2)
    ax.set_yticklabels(ax.get_yticks(), fontsize=14)

    name = 'overall'

    ax.set_title(f'Class Distribution for {name}', fontsize=16)
    ax.set_xlabel('Behavior Class', fontsize=16)
    ax.set_ylabel('Count', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'/app/src/TEST/class_distribution_{name}.pdf', format='pdf')
    plt.close()

    result.to_csv(f'/app/src/TEST/cnn_processed_data_{preprocessing}.csv', index=False)

def create_or_load_data_single(b, s, preprocessing, filepath, create=False):
    """Create or load the single-point dataset.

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
        data_set_creation_single(s, b, preprocessing=preprocessing)

    data = pd.read_csv(filepath)

    print("CNN Data loaded. and created")

    return data

def split_data_single(data):
    """Split single-point data into feature matrix and label vector.

    The function also converts experiment and rat string identifiers into
    integer features.

    Args:
        data: Single-point dataset containing behavior columns.

    Returns:
        Tuple (X, y) where X is a DataFrame and y is a Series.
    """
    data = data.drop(columns=['behavior'])

    # DATA SPLIT TO DATA AND LABELS
    X = data.drop(columns=['behavior_encoded'])
    y = data['behavior_encoded']

    # GET EXPERIMENT AND RAT AS INTEGERS
    X['experiment'] = X['experiment'].str.split('_').str[-1].astype(int)
    X['rat'] = X['rat'].str.split('COP').str[0].astype(int)

    return X, y

class CustomData(pl.LightningDataModule):
    """Lightning DataModule for single-point classification inputs.

    Expects `X` to be a DataFrame that contains columns `experiment` and
    `rat` so splits occur by-rat. The `transform` method flattens per-rat
    sequences into per-sample feature vectors and labels.

    Args:
        X (pd.DataFrame): feature DataFrame including `experiment` and `rat`.
        y (pd.Series or DataFrame): labels aligned with X.
        batch_size (int): dataloader batch size.
    """
    def __init__(self, X, y, batch_size=1):
        super().__init__()
        self.X_df = X.copy()
        self.y_df = y.copy()
        self.batch_size = batch_size

        self.plot_labels_distribution()

    def setup(self, stage=None):
        rat_set_len = len(self.X_df['rat'].unique())

        # split approx. 60, 20, 20 
        train_rat_len = int(rat_set_len * 0.6)
        val_rat_len = int(math.ceil(rat_set_len * 0.2))
        test_rat_len = int(math.ceil(rat_set_len * 0.2))

        rats = np.random.RandomState(seed=42).permutation(self.X_df['rat'].unique())

        rats_train = rats[:train_rat_len]
        rats_val = rats[train_rat_len:train_rat_len + val_rat_len]
        rats_test = rats[train_rat_len + val_rat_len:train_rat_len + val_rat_len + test_rat_len]
        print(rats_train, rats_val, rats_test)

        mask_train = self.X_df['rat'].isin(rats_train)
        X_train = self.X_df[mask_train]
        y_train = self.y_df[mask_train]

        mask_val = self.X_df['rat'].isin(rats_val)
        X_val = self.X_df[mask_val]
        y_val = self.y_df[mask_val]

        mask_test = self.X_df['rat'].isin(rats_test)
        X_test = self.X_df[mask_test]
        y_test = self.y_df[mask_test]


        total_count = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
        print(f'Percentages: {X_train.shape[0]/total_count * 100}%, {X_val.shape[0]/total_count * 100}%, {X_test.shape[0]/total_count * 100}%')

        X_train, y_train = self.transform(X_train, y_train)
        X_val, y_val = self.transform(X_val, y_val)
        X_test, y_test = self.transform(X_test, y_test)

        # remove rat/experiment information
        #X_train = X_train[(X_train.index % 4 == 2) | (X_train.index % 4 == 3)]
        #X_val = X_val[(X_val.index % 4 == 2) | (X_val.index % 4 == 3)]
        #X_test = X_test[(X_test.index % 4 == 2) | (X_test.index % 4 == 3)]

        # remove time information
        X_train = X_train[(X_train.index % 4 == 3)]
        X_val = X_val[(X_val.index % 4 == 3)]
        X_test = X_test[(X_test.index % 4 == 3)]

        print(X_train.shape, y_train.shape, X_val.shape, y_val.shape, X_test.shape, y_test.shape)
        print(X_train.head(), y_train.head())
        

        X_train = torch.tensor(X_train.values, dtype=torch.float32)
        X_train = X_train.reshape(y_train.shape[0], 1, -1)
        y_train = torch.tensor(y_train.values, dtype=torch.long)

        X_val = torch.tensor(X_val.values, dtype=torch.float32)
        X_val = X_val.reshape(y_val.shape[0], 1, -1)
        y_val = torch.tensor(y_val.values, dtype=torch.long)

        X_test = torch.tensor(X_test.values, dtype=torch.float32)
        X_test = X_test.reshape(y_test.shape[0], 1, -1)
        y_test = torch.tensor(y_test.values, dtype=torch.long)

        self.train_dataset = data.TensorDataset(X_train, y_train)
        self.val_dataset = data.TensorDataset(X_val, y_val)
        self.test_dataset = data.TensorDataset(X_test, y_test)


    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=0)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=0)

    def transform(self, data_x, data_y):
        x = pd.DataFrame()
        y = pd.DataFrame()
        prev = 0
        lengths = []

        for (exp, rat), group in data_x.groupby(['experiment', 'rat']):

            seq_len = len(group)
            lengths.append(seq_len)

            transposed_x = group.T.reset_index(drop=True)
            transposed_x.columns = range(len(transposed_x.columns))

            labels = data_y.iloc[prev:prev + len(group)]
            transposed_y = pd.DataFrame(labels).T.reset_index(drop=True)
            transposed_y.columns = range(len(transposed_y.columns))

            prev += len(group)

            x = pd.concat([x, transposed_x], axis=0, ignore_index=True).fillna(-1)
            y = pd.concat([y, transposed_y], axis=0, ignore_index=True).fillna(-1)

        print(f"Sequence lengths: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}")


        mask = (y == -1).any(axis=0)
        if mask.any():
            idx = mask.idxmax() 

        x = x.loc[:, ~mask]
        y = y.loc[:, ~mask]


        return x, y


    def plot_labels_distribution(self):
        pass
        '''name = 'overall'
        y_count = self.y_df.value_counts()

        plt.figure(figsize=(10, 6))
        ax = y_count.plot(kind='bar')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_xlabel('')
        ax.set_ylabel('Count')
        ax.set_title(f'Behavior Label Distribution - {name}', pad=20)
        plt.tight_layout()
        plt.savefig(f'/app/src/CLASSIFICATION/behavior_distribution_single_{name}.pdf', format='pdf')
        plt.close()'''



class CNN(pl.LightningModule):
    def __init__(self, class_weights, **hyparams):
        """PyTorch Lightning 1D CNN classifier used for single-point labeling.

        Keyword arguments configure the network size and training hyperparameters
        (see calls in `main.py` for examples). The model expects input tensors
        of shape (batch, channels=1, length).

        Args:
            class_weights (torch.Tensor): per-class weighting tensor.
            **hyparams: architecture and optimizer hyperparameters.
        """
        super().__init__()
        self.save_hyperparameters()
        self.register_buffer('class_weights', class_weights)


        self.lr = hyparams.get('lr', 1e-3)
        self.dropout1 = hyparams.get('dropout1', 0.4)
        self.dropout2 = hyparams.get('dropout2', 0.3)
        self.conv1_out = hyparams.get('conv1', 64)
        self.conv2_out = hyparams.get('conv2', 128)
        self.conv3_out = hyparams.get('conv3', 256)
        self.conv4_out = hyparams.get('conv4', 256)
        self.kernel_size = hyparams.get('kernel_size', 7)
        self.dilation_base = hyparams.get('dilation_base', 2)
        self.mid = hyparams.get('mid', 128)
        self.low = hyparams.get('low', 64)

        self.conv1 = self._make_block(1, self.conv1_out, kernel_size=self.kernel_size, dilation=self.dilation_base, padding=self.kernel_size//2)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)  # Reduce by 2x
        
        self.conv2 = self._make_residual_block(self.conv1_out, self.conv2_out, dilation=self.dilation_base)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)  # Reduce by 2x
        
        self.conv3 = self._make_residual_block(self.conv2_out, self.conv3_out, dilation=self.dilation_base**2)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)  # Reduce by 2x
        
        self.conv4 = self._make_residual_block(self.conv3_out, self.conv4_out, dilation=self.dilation_base**3)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)  # Reduce by 2x
        
        self.classifier = nn.Sequential(
            nn.Conv1d(self.conv4_out, self.mid, kernel_size=1),
            nn.GroupNorm(8, self.mid),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Conv1d(self.mid, self.low, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(self.low, 13, kernel_size=1)
        )

        self.val_accuracy = Accuracy(task="multiclass", num_classes=13)
        self.val_balanced_accuracy = MulticlassRecall(num_classes=13, average='macro')
        self.val_f1 = MulticlassF1Score(num_classes=13, average='macro')
        
        # Metrics for testing
        self.test_accuracy = Accuracy(task="multiclass", num_classes=13)
        self.test_balanced_accuracy = MulticlassRecall(num_classes=13, average='macro')
        self.test_f1 = MulticlassF1Score(num_classes=13, average='macro')

        self.test_confusion = ConfusionMatrix(task='multiclass', num_classes=13)
    
    def _make_block(self, in_channels, out_channels, kernel_size, dilation, padding):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=padding),
            nn.GroupNorm(8, out_channels),
            nn.ReLU()
        )
    
    def _make_residual_block(self, in_channels, out_channels, dilation):
        padding = dilation * 3
        return ResidualBlock(in_channels, out_channels, kernel_size=7, dilation=dilation, padding=padding)

    def forward(self, x):
        original_length = x.shape[2]

        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.conv4(x)
        x = self.pool4(x)
        
        x = F.interpolate(x, size=original_length, mode='linear', align_corners=False)
        
        x = self.classifier(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights, ignore_index=-1, reduction='mean')
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights, ignore_index=-1, reduction='mean')
        preds = torch.argmax(y_hat, dim=1)

        valid_mask = y != -1
        if valid_mask.any():
            valid_preds = preds[valid_mask]
            valid_y = y[valid_mask]
            acc = self.val_accuracy(valid_preds, valid_y)
            balanced_acc = self.val_balanced_accuracy(valid_preds, valid_y)
            f1 = self.val_f1(valid_preds, valid_y)

        
        self.log('val_loss', loss)
        self.log('val_accuracy', acc)
        self.log('val_balanced_accuracy', balanced_acc)
        self.log('val_f1', f1)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights, ignore_index=-1, reduction='mean')
        preds = torch.argmax(y_hat, dim=1)
        valid_mask = y != -1
        if valid_mask.any():
            valid_preds = preds[valid_mask]
            valid_y = y[valid_mask]
            acc = self.test_accuracy(valid_preds, valid_y)
            balanced_acc = self.test_balanced_accuracy(valid_preds, valid_y)
            f1 = self.test_f1(valid_preds, valid_y)

        self.log('test_accuracy', acc)
        self.log('test_loss', loss)
        self.log('test_balanced_accuracy', balanced_acc)
        self.log('test_f1', f1)

        self.test_confusion.update(valid_preds, valid_y)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
    
    def on_test_epoch_end(self):
        cm = self.test_confusion.compute()
        self.plot_confusion_matrix(cm)

    def plot_confusion_matrix(self, cm):
        fig, ax = plt.subplots(figsize=(12, 10))
        cm_cpu = cm.cpu().numpy()
        from sklearn.metrics import ConfusionMatrixDisplay
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_cpu)
        disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

        plt.title("Random Forest Confusion Matrix", fontsize=16)
        plt.tight_layout()
        plt.savefig(f'/app/src/TEST/cnn_confusion_matrix_single_point.pdf')
        plt.close()


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, padding):
        """Residual block used by the CNN.

        Implements a two-conv sequence with a projection when channels differ.
        """
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=padding)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=padding)
        self.gn2 = nn.GroupNorm(8, out_channels)

        self.projection = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.projection(x)
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        return F.relu(x + residual)
