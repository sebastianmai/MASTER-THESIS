"""Utilities for predictive classification experiments and models."""

from CLASSIFICATION.sequence_full_class import create_or_load_data_sequence
from UTILS.feature_calc import *

import ast
import math

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, ConfusionMatrix
from torchmetrics.classification import MulticlassF1Score, MulticlassRecall
from xgboost import XGBClassifier

def create(behavior_data, signal_data, preprocessing='original', load=True):
    """Load a predictive-task dataset and split it into train/validation/test sets.

    Args:
        behavior_data: Raw behavioral input used when generating the dataset.
        signal_data: Raw signal input used when generating the dataset.
        preprocessing: Name of the preprocessing pipeline or dataset variant.
        load: Kept for API compatibility with the dataset builder.

    Returns:
        A tuple of feature and label splits plus the loaded dataframe.
    """
    if load:
        data = create_data_set_for_predictive_task(behavior_data, signal_data, preprocessing='original', load=True)
        file_path = decision(data, '3s', features=False, multiclass=True, classes=['Mount', 'Intromission','Ejaculation'])
    file_path = f"/app/src/TEST/processed_data_3s_predictive_['Mount', 'Intromission', 'Ejaculation']_True.csv"
    data = pd.read_csv(f'{file_path}')

    X_train, X_val, X_test, y_train, y_val, y_test = train_test_pred(data)

    return X_train, X_val, X_test, y_train, y_val, y_test, data

def create_data_set_for_predictive_task(behavior_data, signal_data, preprocessing='original', load=True):
    """Build a predictive dataset from the raw behavior and signal inputs.

    The current implementation keeps only rows where the current behavior is
    ``Chasing`` and the next behavior belongs to the predictive target set.

    Args:
        behavior_data: Behavioral source data.
        signal_data: Sensor or signal source data.
        preprocessing: Preprocessing variant used to build the cached file.
        load: Whether to create the cached dataset if it does not already exist.

    Returns:
        A pandas DataFrame containing predictive examples.
    """

    filepath = f'/app/src/TEST/processed_data_{preprocessing}_predictive.csv'
    sampled = create_or_load_data_sequence(behavior_data, signal_data, preprocessing=preprocessing, filepath=filepath, create=load)
    
    results = []

    for i, row in sampled.iterrows():
        if i+1 < len(sampled):
            next_behavior = sampled.iloc[i+1]['behavior']
            next_behavior_encoded = sampled.iloc[i+1]['behavior_encoded']
            
            if row['behavior'] == 'Chasing':
                results.append({
                    'signal': row['data'],
                    'behavior': row['behavior'],
                    'behavior_encoded': row['behavior_encoded'],
                    'rat': row['rat'],
                    'cop': row['cop'],
                    'future_behavior': next_behavior,
                    'future_behavior_encoded': next_behavior_encoded
                })
    data = pd.DataFrame(results)

    for row in data.itertuples():
        if row.future_behavior not in ['Mount', 'Intromission', 'Ejaculation']:
            data.drop(row.Index, inplace=True)

    return data

def decision(data, window, features=False, multiclass=False, classes=None):
    """Convert rows into fixed signal windows or engineered feature vectors.

    Args:
        data: Input dataframe with serialized signals and labels.
        window: Window size to extract from the end of each signal.
        features: When True, compute handcrafted features instead of raw windows.
        multiclass: Whether to keep all future behaviors as-is.
        classes: Target classes used when collapsing labels into ``Other``.

    Returns:
        Path to the generated CSV file.
    """

    data['signal'] = data['signal'].apply(ast.literal_eval)
    result = pd.DataFrame()

    for row in data.itertuples():
        signal = row.signal
        behavior = row.behavior
        behavior_encoded = row.behavior_encoded
        future_behavior = row.future_behavior
        future_behavior_encoded = row.future_behavior_encoded
        rat = row.rat.split('COP')[0]

        if not multiclass:
            if future_behavior not in classes:
                future_behavior = 'Other'
                future_behavior_encoded = 0
            

        length = None

        if window == '500ms':
            signal_window = signal[-50:]
            length = 50
        elif window == '250ms':
            signal_window = signal[-25:]
            length = 25
        elif window == '1s':
            signal_window = signal[-100:]
            length = 100
        elif window == '3s':
            signal_window = signal[-300:]
            length = 300
        else:
            raise ValueError("Invalid window size. Choose from '1s', '500ms', or '250ms'.")
        
        if features:

            if len(signal_window) != length or length == None:
                print(f"Warning: Signal window length {len(signal_window)} does not match expected length {length}. Skipping this segment.")
                continue

            time = np.arange(length)

            mobility, complexity = hjorth_parameters(signal_window)
            lag1_ac = autocorrelation(signal_window)[0]
            lag10_ac = autocorrelation(signal_window)[1]

            
            data_segments = {
                'mean': [mean(signal_window)],
                'variance': [variance(signal_window)],
                'kurtosis': [kurtosis(signal_window)],
                'skewness': [skewness(signal_window)],
                'max_value': [max_value(signal_window)],
                'min_value': [min_value(signal_window)],
                'hjorth_mobility': [mobility],
                'hjorth_complexity': [complexity],
                'iqr': [percentile_features(signal_window)],
                'slope': [slope(signal_window)],
                'wavelet_entropy': [wavelet_entropy(signal_window)],
                'zero_crossings': [zero_crossings(signal_window)],
                'power_spectral_entropy': [power_spectral_entropy(signal_window)],
                'permutation_entropy': [permutation_entropy(signal_window)],
                'energy': [energy(signal_window)],
                'dominant_frequency': [dominant_frequency(signal_window)],
                'var_of_derivative': [var_of_derivative(signal_window)],
                'range': [ranges(signal_window)],
                'line_length': [line_length(signal_window)],
                'number_of_peaks': [number_of_peaks(signal_window)],
                'peak_rate': [peak_rate(signal_window)],
                'auc': [auc(signal_window, time)],
                'lag1_autocorrelation': [lag1_ac],
                'lag10_autocorrelation': [lag10_ac],
                'rat': [rat],
                'cop': [row.cop],
                'behavior': [behavior],
                'behavior_encoded': [behavior_encoded],
                'future_behavior': [future_behavior],
                'future_behavior_encoded': [future_behavior_encoded]
            }
            segment_df = pd.DataFrame.from_dict(data_segments)
            result = pd.concat([result, segment_df], ignore_index=True)
        else:

            if len(signal_window) != length or length == None:
                print(f"Warning: Signal window length {len(signal_window)} does not match expected length {length}. Skipping this segment.")
                continue
            
            data_segments = {
                'signal': [signal_window],
                'rat': [rat],
                'cop': [row.cop],
                'behavior': [behavior],
                'behavior_encoded': [behavior_encoded],
                'future_behavior': [future_behavior],
                'future_behavior_encoded': [future_behavior_encoded]
            }
            segment_df = pd.DataFrame.from_dict(data_segments)
            result = pd.concat([result, segment_df], ignore_index=True)
        
    
    result.to_csv(f'/app/src/TEST/processed_data_{window}_predictive_{classes}_{multiclass}.csv', index=False)

    return f'/app/src/TEST/processed_data_{window}_predictive_{classes}_{multiclass}.csv'


# ------------------------------------------------------- Statistical ML -------------------------------------------------------

def train_test_pred(data):
    """Split data by rat so train, validation, and test sets remain disjoint.

    Args:
        data: DataFrame containing ``rat`` and ``future_behavior`` columns.

    Returns:
        X/y splits for train, validation, and test partitions.
    """

    rat_set_len = len(data['rat'].unique())

    all_classes = set(data['future_behavior'].unique())

    train_rat_len = int(rat_set_len * 0.6)
    val_rat_len = int(math.ceil(rat_set_len * 0.2))
    test_rat_len = int(math.ceil(rat_set_len * 0.2))

    all_rats = data['rat'].unique()
    found_valid_split = False
    max_attempts = 1000

    for seed in range(max_attempts):
        rats = np.random.RandomState(seed=seed).permutation(all_rats)

        rats_train = rats[:train_rat_len]
        rats_val = rats[train_rat_len:train_rat_len + val_rat_len]
        rats_test = rats[train_rat_len + val_rat_len:train_rat_len + val_rat_len + test_rat_len]

        classes_train = set(data[data['rat'].isin(rats_train)]['future_behavior'].unique())
        classes_val = set(data[data['rat'].isin(rats_val)]['future_behavior'].unique())
        classes_test = set(data[data['rat'].isin(rats_test)]['future_behavior'].unique())

        if classes_train == all_classes and classes_val == all_classes and classes_test == all_classes:
            found_valid_split = True
            print(f"Valid split found at seed {seed}")
            print(rats_train, rats_val, rats_test)
            break
    if not found_valid_split:
        print("No possibility: could not find a split where all classes are present in all sets.")
        seed = 42
        rats = np.random.RandomState(seed=seed).permutation(all_rats)

        rats_train = rats[:train_rat_len]
        rats_val = rats[train_rat_len:train_rat_len + val_rat_len]
        rats_test = rats[train_rat_len + val_rat_len:train_rat_len + val_rat_len + test_rat_len]
        print(rats_train, rats_val, rats_test)

    mask_train = data['rat'].isin(rats_train)
    X_train = data[mask_train].drop(['cop', 'rat', 'behavior', 'behavior_encoded', 'future_behavior', 'future_behavior_encoded'], axis=1).reset_index(drop=True)
    y_train = data[mask_train]['future_behavior_encoded'].reset_index(drop=True)

    mask_val = data['rat'].isin(rats_val)
    X_val = data[mask_val].drop(['cop', 'rat', 'behavior', 'behavior_encoded', 'future_behavior', 'future_behavior_encoded'], axis=1).reset_index(drop=True)
    y_val = data[mask_val]['future_behavior_encoded'].reset_index(drop=True)

    mask_test = data['rat'].isin(rats_test)
    X_test = data[mask_test].drop(['cop', 'rat', 'behavior', 'behavior_encoded', 'future_behavior', 'future_behavior_encoded'], axis=1).reset_index(drop=True)
    y_test = data[mask_test]['future_behavior_encoded'].reset_index(drop=True)

    print("Train class distribution:\n", y_train.value_counts().sort_index())
    print("Validation class distribution:\n", y_val.value_counts().sort_index())
    print("Test class distribution:\n", y_test.value_counts().sort_index())

    return X_train, X_val, X_test, y_train, y_val, y_test

def feature_separation_predictive(X_train, X_val, X_test, y_train, y_val, y_test, preprocessing='original'):
    """Visualize class separation in the feature space using PCA.

    Args:
        X_train: Training features.
        X_val: Validation features, accepted for API consistency.
        X_test: Test features.
        y_train: Training labels.
        y_val: Validation labels, accepted for API consistency.
        y_test: Test labels.
        preprocessing: Identifier used in the output filename.
    """

    sc = StandardScaler()

    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    pca = PCA(n_components=2)

    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    max_points = 2000
    if X_train.shape[0] > max_points:
        class_counts = pd.Series(y_train).value_counts()
        can_stratify = (class_counts >= 2).all()
        
        if can_stratify:
            x_use, x_not_use, y_use, y_not_use = train_test_split(
                X_train, y_train, train_size=max_points, stratify=y_train, random_state=42
            )
        else:
            x_use, x_not_use, y_use, y_not_use = train_test_split(
                X_train, y_train, train_size=max_points, random_state=42
            )

    if X_test.shape[0] > max_points:
        class_counts_test = pd.Series(y_test).value_counts()
        can_stratify_test = (class_counts_test >= 2).all()
        
        if can_stratify_test:
            x_use_test, x_not_use, y_use_test, y_not_use = train_test_split(
                X_test, y_test, train_size=max_points, stratify=y_test, random_state=42
            )
        else:
            x_use_test, x_not_use, y_use_test, y_not_use = train_test_split(
                X_test, y_test, train_size=max_points, random_state=42
            )
    else:
        x_use, y_use = X_train, y_train
        x_use_test, y_use_test = X_test, y_test
        
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(x_use[:, 0], x_use[:, 1], c=y_use, alpha=0.6)

    plt.colorbar(scatter, ticks=np.unique(y_use))
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title('PCA - Training Set')
    
    # Test set
    plt.subplot(1, 2, 2)
    scatter = plt.scatter(x_use_test[:, 0], x_use_test[:, 1], c=y_use_test, alpha=0.6)
    plt.colorbar(scatter, ticks=np.unique(y_use))
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title('PCA - Test Set')
    plt.tight_layout()
    plt.show()
    plt.savefig(f'/app/src/TEST/pca_feature_separation_{preprocessing}_predictive.pdf', format='pdf')

def plot_confusion_matrix(cm, labels, algorithm):    
    """Save a labeled confusion-matrix plot for a classical model.

    Args:
        cm: Confusion matrix values.
        labels: Class labels displayed on the axes.
        algorithm: Name used in the figure title and output filename.
    """

    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)
    plt.title(f"{algorithm} Confusion Matrix", fontsize=16)
    plt.tight_layout()
    plt.savefig(f'/app/src/TEST/{algorithm.lower()}_confusion_matrix_predictive.pdf')
    plt.close()

def random_forest_predictive(X_train, X_val, X_test, y_train, y_val, y_test):
    """Tune and evaluate a random-forest baseline for the predictive task.

    Args:
        X_train: Training features.
        X_val: Validation features used during Optuna search.
        X_test: Held-out test features.
        y_train: Training labels.
        y_val: Validation labels.
        y_test: Held-out test labels.
    """

    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 10, 100, step=5)
        max_depth = trial.suggest_int('max_depth', 3, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])

        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train, y_train)
        return f1_score(y_val, model.predict(X_val), average='macro')
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train, X_val]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)

    rf = RandomForestClassifier(**study.best_params, class_weight='balanced', random_state=42)
    rf.fit(X_trainval, y_trainval)

    y_pred = rf.predict(X_test)

    y_train_pred = rf.predict(X_train)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_balanced_acc = balanced_accuracy_score(y_train, y_train_pred)
    train_macro_f1 = f1_score(y_train, y_train_pred, average='macro')

    print(f"Random Forest Train Accuracy: {train_accuracy:.4f}")
    print(f"Random Forest Train Balanced Accuracy: {train_balanced_acc:.4f}")
    print(f"Random Forest Train Macro F1 Score: {train_macro_f1:.4f}")
    
    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    print(f"Random Forest Accuracy: {accuracy:.4f}")
    print(f"Random Forest Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Random Forest Macro F1 Score: {macro_f1:.4f}")

    cm = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='Random Forest')

def svm_predictive(X_train, X_val, X_test, y_train, y_val, y_test):
    """Tune and evaluate an SVM baseline for the predictive task.

    Args:
        X_train: Training features.
        X_val: Validation features used during Optuna search.
        X_test: Held-out test features.
        y_train: Training labels.
        y_val: Validation labels.
        y_test: Held-out test labels.
    """

    def objective(trial):
        C = trial.suggest_float('C', 1e-2, 1e3, log=True)
        gamma = trial.suggest_float('gamma', 1e-4, 1e1, log=True)
        '''poly'''
        kernel = trial.suggest_categorical('kernel', ['rbf', 'linear'])

        model = SVC(C=C, gamma=gamma, kernel=kernel, class_weight='balanced', random_state=42)
        model.fit(X_train, y_train)
        return f1_score(y_val, model.predict(X_val), average='macro')

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=5, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train, X_val]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)

    svm = SVC(**study.best_params, class_weight='balanced', random_state=42)
    svm.fit(X_trainval, y_trainval)

    y_pred = svm.predict(X_test)

    y_train_pred = svm.predict(X_train)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_balanced_acc = balanced_accuracy_score(y_train, y_train_pred)
    train_macro_f1 = f1_score(y_train, y_train_pred, average='macro')

    print(f"SVM Train Accuracy: {train_accuracy:.4f}")
    print(f"SVM Train Balanced Accuracy: {train_balanced_acc:.4f}")
    print(f"SVM Train Macro F1 Score: {train_macro_f1:.4f}")

    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    print(f"SVM Accuracy: {accuracy:.4f}")
    print(f"SVM Balanced Accuracy: {balanced_acc:.4f}")
    print(f"SVM Macro F1 Score: {f1:.4f}")

    cm = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='SVM')

def xgboost_predictive(X_train, X_val, X_test, y_train, y_val, y_test):
    """Tune and evaluate an XGBoost baseline for the predictive task.

    Args:
        X_train: Training features.
        X_val: Validation features used during Optuna search.
        X_test: Held-out test features.
        y_train: Training labels.
        y_val: Validation labels.
        y_test: Held-out test labels.
    """

    y_train = y_train.map({3: 0, 8: 1, 9: 2})
    y_val   = y_val.map({3: 0, 8: 1, 9: 2})
    y_test  = y_test.map({3: 0, 8: 1, 9: 2})

    weights = compute_sample_weight("balanced", y_train)

    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 100, 500, step=100)
        max_depth = trial.suggest_int('max_depth', 3, 10)
        learning_rate = trial.suggest_float('learning_rate', 1e-3, 0.3, log=True)
        subsample = trial.suggest_float('subsample', 0.6, 1.0)
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.6, 1.0)
        min_child_weight = trial.suggest_int('min_child_weight', 1, 10)
        gamma = trial.suggest_float('gamma', 1e-8, 1.0, log=True)
        reg_alpha = trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True)
        reg_lambda = trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True)

        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train, sample_weight=weights)
        return f1_score(y_val, model.predict(X_val), average='macro')

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train, X_val]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)
    weights_trainval = compute_sample_weight("balanced", y_trainval)
    
    xgb = XGBClassifier(**study.best_params, eval_metric='mlogloss', random_state=42, n_jobs=-1)
    xgb.fit(X_trainval, y_trainval, sample_weight=weights_trainval)
    y_pred = xgb.predict(X_test)

    y_train_pred = xgb.predict(X_train)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_balanced_acc = balanced_accuracy_score(y_train, y_train_pred)
    train_macro_f1 = f1_score(y_train, y_train_pred, average='macro')

    print(f"XGBoost Train Accuracy: {train_accuracy:.4f}")
    print(f"XGBoost Train Balanced Accuracy: {train_balanced_acc:.4f}")
    print(f"XGBoost Train Macro F1 Score: {train_macro_f1:.4f}")

    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    print(f"XGBoost Accuracy: {accuracy:.4f}")
    print(f"XGBoost Balanced Accuracy: {balanced_acc:.4f}")
    print(f"XGBoost Macro F1 Score: {macro_f1:.4f}")


    y_train = y_train.map({0: 3, 1: 8, 2: 9})
    y_val   = y_val.map({0: 3, 1: 8, 2: 9})
    y_test  = y_test.map({0: 3, 1: 8, 2: 9})

    y_pred_display = pd.Series(y_pred).map({0: 3, 1: 8, 2: 9})

    cm = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_display)
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='XGBoost')

class CustomData_predictive(pl.LightningDataModule):
    """Lightning data module that prepares sequence tensors for CNN training."""

    def __init__(self, X, y, batch_size=1):
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size

    def setup(self, stage=None):

        data = self.X.copy()
        data['signal'] = data['signal'].apply(ast.literal_eval)
        data['future_behavior'] = self.y

        X_train, X_val, X_test, y_train, y_val, y_test = train_test_pred(data)


        # needs to be remapped to 0,1,2 for PyTorch CrossEntropyLoss
        y_train = y_train.map({3:0, 8:1, 9:2})
        y_val = y_val.map({3: 0, 8: 1, 9: 2})
        y_test = y_test.map({3: 0, 8: 1, 9: 2})

        X_train = torch.tensor(np.stack(X_train['signal'].values), dtype=torch.float32)
        X_val = torch.tensor(np.stack(X_val['signal'].values), dtype=torch.float32)
        X_test = torch.tensor(np.stack(X_test['signal'].values), dtype=torch.float32)

        y_train = torch.tensor(y_train.values, dtype=torch.long)
        y_val = torch.tensor(y_val.values, dtype=torch.long)
        y_test = torch.tensor(y_test.values, dtype=torch.long)

        X_train = X_train.unsqueeze(1)
        X_val = X_val.unsqueeze(1)
        X_test = X_test.unsqueeze(1)


        print(f"Train set: {X_train.shape}, {y_train.shape}")
        print(f"Validation set: {X_val.shape}, {y_val.shape}")
        print(f"Test set: {X_test.shape}, {y_test.shape}")

        self.train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
        self.val_dataset = torch.utils.data.TensorDataset(X_val, y_val)
        self.test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)

class PredictiveData(pl.LightningModule):
    """1D CNN for predictive classification on sequence windows.

    Args:
        num_classes: Number of target classes.
        class_weights: Per-class loss weights used in cross-entropy.
    """

    def __init__(self, num_classes, class_weights):
        super().__init__()
        self.save_hyperparameters(ignore=['class_weights'])
        self.register_buffer('class_weights', class_weights)

        '''
        self.features = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
        '''
        self.dropout1 = 0.4
        self.dropout2 = 0.3
        self.conv1_out = 64
        self.conv2_out = 128
        self.conv3_out = 256
        self.conv4_out = 256
        self.kernel_size = 7
        self.dilation_base = 2
        self.mid = 128
        self.low = 64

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
            nn.Conv1d(self.low, num_classes, kernel_size=1)
        )

        # Metrics for validation
        self.val_accuracy = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_balanced_accuracy = MulticlassRecall(num_classes=num_classes, average='macro')  # CORRECTED
        self.val_f1 = MulticlassF1Score(num_classes=num_classes, average='macro')
        
        # Metrics for testing
        self.test_accuracy = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_balanced_accuracy = MulticlassRecall(num_classes=num_classes, average='macro')  # CORRECTED
        self.test_f1 = MulticlassF1Score(num_classes=num_classes, average='macro')

        self.confusion_matrix = ConfusionMatrix(task='multiclass', num_classes=num_classes)
    
    def _make_block(self, in_channels, out_channels, kernel_size, dilation, padding):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=padding),
            nn.GroupNorm(8, out_channels),
            nn.ReLU()
        )
    
    def _make_residual_block(self, in_channels, out_channels, dilation):
        padding = dilation * 3
        return ResidualBlock(in_channels, out_channels, kernel_size=7, dilation=dilation, padding=padding)
    '''
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    '''
    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.conv4(x)
        x = self.pool4(x)

        x = x.mean(dim=2)
        x = x.unsqueeze(2) 
        
        x = self.classifier(x)
        x = x.squeeze(2)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y, weight=self.class_weights)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y, weight=self.class_weights)
        preds = torch.argmax(logits, dim=1)

        acc = self.val_accuracy(preds, y)
        balanced_acc = self.val_balanced_accuracy(preds, y)
        f1_macro = self.val_f1(preds, y)

        self.log('val_loss', loss)
        self.log('val_accuracy', acc)
        self.log('val_balanced_accuracy', balanced_acc)
        self.log('val_f1_macro', f1_macro)

    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = F.cross_entropy(y_hat, y, weight=self.class_weights)
        preds = torch.argmax(y_hat, dim=1)

        acc = self.test_accuracy(preds, y)
        balanced_acc = self.test_balanced_accuracy(preds, y)
        f1_macro = self.test_f1(preds, y)

        self.log('test_loss', loss)
        self.log('test_accuracy', acc)
        self.log('test_balanced_accuracy', balanced_acc)
        self.log('test_f1_macro', f1_macro)
        self.confusion_matrix.update(preds, y)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def on_test_epoch_end(self):
        cm = self.confusion_matrix.compute()
        self.plot_confusion_matrix(cm)

    def plot_confusion_matrix(self, cm, display_labels=[0, 8, 9]):
        fig, ax = plt.subplots(figsize=(12, 10))
        cm_cpu = cm.cpu().numpy()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_cpu, display_labels=display_labels)
        disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

        plt.title("CNN Confusion Matrix", fontsize=16)
        plt.tight_layout()
        plt.savefig(f'/app/src/TEST/cnn_confusion_matrix_predictive_3s_mount_binary_new.pdf')
        plt.close()

class ResidualBlock(nn.Module):
    """Residual 1D convolution block used by the predictive CNN.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
        dilation: Dilation factor for both convolutions.
        padding: Padding applied to preserve length.
    """

    def __init__(self, in_channels, out_channels, kernel_size, dilation, padding):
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
    