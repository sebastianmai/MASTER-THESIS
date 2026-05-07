"""
sequence_data
=============

Utilities for sequence-based behavioral classification combining classical ML and
deep learning approaches. Provides functions for data creation, preprocessing, 
splitting, and model training/evaluation. Supports windows of 1s, 2s, or 5s
containing neural signal data labeled with behaviors.

Public API
----------
- create_or_load_data_sequence(behavior_data, signal_data, preprocessing, filepath, create)
- remove_duplicated_behaviors(behavior_data)
- get_behavior(start, end, time)
- split(data) : 60/20/20 train/val/test split with stratification
- Classical classifiers: RandomForestClassifier, SVC, XGBClassifier
- `SequenceData` : LightningDataModule for CNN training
- `CNNSequenceModel` : CNN classifier using PyTorch Lightning

"""

import pandas as pd
import numpy as np
import re
import math

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
import optuna

import matplotlib.pyplot as plt

import torch
from torch import nn
import torch.nn.functional as F
import lightning.pytorch as pl
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, ConfusionMatrix
from torchmetrics.classification import MulticlassRecall, MulticlassF1Score

from UTILS.feature_calc import *
from UTILS.data_creation import remove_duplicated_behaviors
from UTILS.data_creation import get_behavior

def get_majority_behavior(data_window, data_time_window, rat, cop, behavior_data):
    """
    Determine the majority behavior within a time window.
    
    Counts occurrences of each behavior within the window and returns the behavior
    with the most occurrences if it meets the 80% threshold requirement.
    
    Args:
        data_window: Neural signal data for the window
        data_time_window: Time values for the window
        rat (str): Rat identifier
        cop (str): COP (context/pair) identifier
        behavior_data (dict): Behavior annotation data
    
    Returns:
        str: The majority behavior name, or 'unknown' if no behavior meets threshold
    """
    behavior_counts = {}
    count_t = 0

    for t in data_time_window:
        count_t += 1
        behavior = get_behavior(behavior_data[cop][rat]['Start'], behavior_data[cop][rat]['End'], t)
        
        if behavior in behavior_counts:
            behavior_counts[behavior] += 1
        else:
            behavior_counts[behavior] = 1

    # has to be at least 80% of the window to be considered majority
    threshold = count_t * 0.8

    majority_behavior = max(behavior_counts, key=behavior_counts.get)

    if behavior_counts[majority_behavior] >= threshold:
        return majority_behavior
    return 'unknown'


def data_new_sequence(behavior_data, signal_data, include_time=False, preprocessing='original'):
    """
    Create sequence data by windowing neural signals and annotating with behaviors.
    
    Processes signal data with 2-second windows (200 samples at 100Hz) and 50% overlap.
    Extracts raw signal windows and annotates each with the majority behavior label.
    
    Args:
        behavior_data (dict): Behavior annotation data {cop_id: {rat_id: {...}}}
        signal_data (pd.DataFrame): Neural signal data with columns for experiment_name,
            rat_identifier, zscore_cor, and time_cor
        include_time (bool): Whether to include time information (default: False)
        preprocessing (str): Preprocessing method ('original', 'MYMETHOD', 'IRLS')
    
    Returns:
        None: Saves output to CSV file at
            /app/src/CLASSIFICATION/DATA/sequence_data_features_{preprocessing}_2s.csv
    """

    remove_duplicated_behaviors(behavior_data)

    if preprocessing == 'MYMETHOD' or preprocessing == 'IRLS':
        signal_data = signal_data.drop(['blue', 'uv', 'dFF'], axis=1)
    else:
        signal_data = signal_data.drop(['blue', 'uv', 'dFF', 'zscore', 'time', 'blue_cor', 'uv_cor', 'dFF_cor'], axis=1)

    result = pd.DataFrame()
    temp = []

    for cop in behavior_data:
        for rat in behavior_data[cop]:
            print(f"Processing COP: {cop}, RAT: {rat}")
            name = f'dict_dFF_GCaMP6_COP_{cop}'
            
            mask = (signal_data['experiment_name'] == name) & (signal_data['rat_identifier'] == rat)
            data = signal_data[mask]
            zscore = data['zscore_cor'].iloc[0]
            time = data['time_cor'].iloc[0]

            start = behavior_data[cop][rat]['Start']
            end = behavior_data[cop][rat]['End']

            # 100 = 1 second window
            # 200 = 2 second window
            # 500 = 5 second window

            WINDOW = 100
            STEP = WINDOW // 2  # 50% overlap


            for idx in range(0, len(time), STEP):
                window_indices = range(idx, min(idx + WINDOW, len(time)))

                start_time_index = window_indices.start
                end_time_index = window_indices.stop

                data_window = zscore[start_time_index:end_time_index]
                data_time_window = time[start_time_index:end_time_index]

                if len(data_window) < WINDOW:
                    continue

                behavior = get_majority_behavior(data_window, data_time_window, rat, cop, behavior_data)

                mobility, complexity = hjorth_parameters(data_window)
                lag1, lag10 = autocorrelation(data_window)

                rat_split = re.split(r'COP', rat)[0]

                temp.append({
                    'cop': cop,
                    'rat': rat_split,
                    'behavior': behavior,
                    'data_window': data_window
                })
                '''
                temp.append({
                    'cop': cop,
                    'rat': rat,
                    'behavior': behavior,
                    'mean': mean(data_window),
                    'max_value': max_value(data_window),
                    'min_value': min_value(data_window),
                    'hjorth_mobility': mobility,
                    'hjorth_complexity': complexity,
                    'kurtosis': kurtosis(data_window),
                    'skewness': skewness(data_window),
                    'line_length': line_length(data_window),
                    'iqr': percentile_features(data_window),
                    'slope': slope(data_window),
                    'wavelet_entropy': wavelet_entropy(data_window),
                    'zero_crossings': zero_crossings(data_window),
                    'power_spectral_entropy': power_spectral_entropy(data_window),
                    'dominant_frequency': dominant_frequency(data_window),
                    'energy': energy(data_window),
                    'number_of_peaks': number_of_peaks(data_window),
                    'permutation_entropy': permutation_entropy(data_window),
                    'var_of_derivative': var_of_derivative(data_window),
                    'range': ranges(data_window),
                    'var': variance(data_window),
                    'peak_rate': peak_rate(data_window),
                    'auc': auc(data_window, data_time_window),
                    'lag1_autocorrelation': lag1,
                    'lag10_autocorrelation': lag10
                })'''
    result = pd.DataFrame(temp)
    result.to_csv(f'/app/src/TEST/sequence_data_raw_{preprocessing}_1s.csv', index=False)
    return

def plot_class_distribution(data, name, le):
    """
    Plot and save class distribution as a PDF bar chart.
    
    Args:
        data (pd.Series): Series containing class labels
        name (str): Name for the plot title and output file
        le (LabelEncoder): Fitted label encoder for class mapping
    
    Returns:
        None: Displays and saves plot to
            /app/src/CLASSIFICATION/DATA/class_distribution_{name}.pdf
    """
    counts = data.value_counts().sort_values(ascending=False)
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

    ax.set_title(f'Class Distribution for {name}', fontsize=16)
    ax.set_xlabel('Behavior Class', fontsize=16)
    ax.set_ylabel('Count', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'/app/src/TEST/class_distribution_{name}.pdf', format='pdf')
    plt.show()


def train_test(data, features=False, mask_unknown=True):
    """
    Split data into train/validation/test sets stratified by rat.
    
    Performs stratified train/validation/test split (60/20/20) ensuring all
    behavior classes appear in each split. Filters out rare behaviors (≤3 samples)
    and optionally removes 'unknown' behavior labels.
    
    Args:
        data (pd.DataFrame): Data with columns 'cop', 'rat', 'behavior', and either
            'data_window' (if features=False) or feature columns
        features (bool): Whether data contains computed features (default: False)
        mask_unknown (bool): Whether to remove 'unknown' behavior class (default: True)
    
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test) DataFrames/Series
    """
    indices = data['behavior'].value_counts()

    exclude = []

    for index in indices.index:
        if indices[index] <= 3:
            exclude.append(index)

    for item in exclude:
        mask = data['behavior'] != f'{item}'
        data = data[mask].reset_index(drop=True)

    if not features:
        data_window_lists = data['data_window'].str.strip('[]').str.split().apply(lambda x: [float(v) for v in x])
        data_window_expanded = pd.DataFrame(
            data_window_lists.tolist(),
            columns=[f'{i}' for i in range(len(data_window_lists.iloc[0]))]
        )
        
        data = pd.concat([data[['cop', 'rat', 'behavior']], data_window_expanded], axis=1)
    else:
        data['rat'] = data['rat'].apply(lambda x: re.split(r'COP', x)[0])

    if mask_unknown:
        mask = data['behavior'] != 'unknown'
        data = data[mask].reset_index(drop=True)

    rat_set_len = len(data['rat'].unique())

    le = LabelEncoder()
    data['behavior'] = le.fit_transform(data['behavior'])

    behavior_named = pd.Series(le.inverse_transform(data['behavior']))
    plot_class_distribution(behavior_named, 'all_except_5s', le)

    all_classes = set(data['behavior'].unique())

    # split approx. 60, 20, 20 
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

        classes_train = set(data[data['rat'].isin(rats_train)]['behavior'].unique())
        classes_val = set(data[data['rat'].isin(rats_val)]['behavior'].unique())
        classes_test = set(data[data['rat'].isin(rats_test)]['behavior'].unique())

        if classes_train == all_classes and classes_val == all_classes and classes_test == all_classes:
            found_valid_split = True
            break

    if not found_valid_split:
        seed = 42
        rats = np.random.RandomState(seed=seed).permutation(all_rats)

        rats_train = rats[:train_rat_len]
        rats_val = rats[train_rat_len:train_rat_len + val_rat_len]
        rats_test = rats[train_rat_len + val_rat_len:train_rat_len + val_rat_len + test_rat_len]

    mask_train = data['rat'].isin(rats_train)
    X_train = data[mask_train].drop(['cop', 'rat', 'behavior'], axis=1).reset_index(drop=True)
    y_train = data[mask_train]['behavior'].reset_index(drop=True)

    mask_val = data['rat'].isin(rats_val)
    X_val = data[mask_val].drop(['cop', 'rat', 'behavior'], axis=1).reset_index(drop=True)
    y_val = data[mask_val]['behavior'].reset_index(drop=True)

    mask_test = data['rat'].isin(rats_test)
    X_test = data[mask_test].drop(['cop', 'rat', 'behavior'], axis=1).reset_index(drop=True)
    y_test = data[mask_test]['behavior'].reset_index(drop=True)

    y_train_named = pd.Series(le.inverse_transform(y_train))
    y_val_named   = pd.Series(le.inverse_transform(y_val))
    y_test_named  = pd.Series(le.inverse_transform(y_test))

    #plot_class_distribution(y_train_named, 'train_3_class_except_5s', le)
    #plot_class_distribution(y_val_named, 'val_3_class_except_5s', le)
    #plot_class_distribution(y_test_named, 'test_3_class_except_5s', le)

    return X_train, X_val, X_test, y_train, y_val, y_test

def check_feature_separation_sequence(preprocessing='original'):
    """
    Visualize feature separation using PCA for sequence data.
    
    Loads preprocessed sequence features, applies PCA reduction to 2 components,
    and plots the training and test sets to visualize class separability.
    
    Args:
        preprocessing (str): Preprocessing method identifier ('original', 'MYMETHOD', 'IRLS')
    
    Returns:
        None: Displays and saves PCA plot
    """

    input_path = f'/app/src/TEST/sequence_data_features_{preprocessing}_5s.csv'
    data = pd.read_csv(input_path)

    #behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = ~data['behavior'].isin(behavior_to_remove)
    data = data[mask].reset_index(drop=True)

    X_train, X_val, X_test, y_train, y_val, y_test = train_test(data, features=True, mask_unknown=True)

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
    plt.savefig(f'/app/src/TEST/pca_feature_separation_{preprocessing}_5s_except_three_class.pdf', format='pdf')

#-----------------------classification------------------------

def normalize_sequence_data(X_train, X_val, X_test):
    """
    Normalize feature data using StandardScaler.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_val (pd.DataFrame): Validation features
        X_test (pd.DataFrame): Test features
    
    Returns:
        tuple: (X_train_norm, X_val_norm, X_test_norm) as numpy arrays
    """
    sc = StandardScaler()

    X_train = sc.fit_transform(X_train)
    X_val = sc.transform(X_val)
    X_test = sc.transform(X_test)

    return X_train, X_val, X_test

def random_forest_sequence(preprocessing='original', sec=5):
    """
    Train Random Forest classifier with hyperparameter optimization.
    
    Uses Optuna to optimize hyperparameters and evaluates on test set with
    accuracy, balanced accuracy, and macro F1 score metrics.
    
    Args:
        preprocessing (str): Preprocessing method ('original', 'MYMETHOD', 'IRLS')
        sec (int): Window duration in seconds (default: 5)
    
    Returns:
        None: Prints metrics and saves confusion matrix
    """
    input_path = f'/app/src/TEST/sequence_data_features_{preprocessing}_{sec}s.csv'
    data = pd.read_csv(input_path)

    # behavior mask
    #behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = ~data['behavior'].isin(behavior_to_remove)
    data = data[mask].reset_index(drop=True)

    print('rf:', data['behavior'].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = train_test(data, features=True)
    return

    X_train_norm, X_val_norm, X_test_norm = X_train, X_val, X_test

    if isinstance(X_train_norm, np.ndarray):
        X_train_norm = pd.DataFrame(X_train_norm, columns=X_train.columns)
        X_val_norm = pd.DataFrame(X_val_norm, columns=X_val.columns)
        X_test_norm = pd.DataFrame(X_test_norm, columns=X_test.columns)

    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 10, 100, step=5)
        max_depth = trial.suggest_int('max_depth', 3, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])

        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train_norm, y_train)
        return f1_score(y_val, model.predict(X_val_norm), average='macro')
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train_norm, X_val_norm]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)

    rf = RandomForestClassifier(**study.best_params, class_weight='balanced', random_state=42)
    rf.fit(X_trainval, y_trainval)

    y_pred = rf.predict(X_test_norm)

    y_train_pred = rf.predict(X_train_norm)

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
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='Random Forest', sec=sec)

def svm_sequence(preprocessing='original', sec=5):
    """
    Train SVM classifier with hyperparameter optimization.
    
    Uses Optuna to optimize C, gamma, and kernel hyperparameters.
    Evaluates with accuracy, balanced accuracy, and macro F1 score.
    
    Args:
        preprocessing (str): Preprocessing method ('original', 'MYMETHOD', 'IRLS')
        sec (int): Window duration in seconds (default: 5)
    
    Returns:
        None: Prints metrics and saves confusion matrix
    """
    input_path = f'/app/src/TEST/sequence_data_features_{preprocessing}_{sec}s.csv'
    data = pd.read_csv(input_path)

    # behavior mask
    #behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = ~data['behavior'].isin(behavior_to_remove)
    data = data[mask].reset_index(drop=True)

    print(data['behavior'].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = train_test(data, features=True)
    
    X_train_norm, X_val_norm, X_test_norm = normalize_sequence_data(X_train, X_val, X_test)

    if isinstance(X_train_norm, np.ndarray):
        X_train_norm = pd.DataFrame(X_train_norm, columns=X_train.columns)
        X_val_norm = pd.DataFrame(X_val_norm, columns=X_val.columns)
        X_test_norm = pd.DataFrame(X_test_norm, columns=X_test.columns)


    def objective(trial):
        C = trial.suggest_float('C', 1e-2, 1e3, log=True)
        gamma = trial.suggest_float('gamma', 1e-4, 1e1, log=True)
        kernel = trial.suggest_categorical('kernel', ['rbf', 'linear', 'poly'])

        model = SVC(C=C, gamma=gamma, kernel=kernel, class_weight='balanced', random_state=42)
        model.fit(X_train_norm, y_train)
        return f1_score(y_val, model.predict(X_val_norm), average='macro')

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train_norm, X_val_norm]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)

    svm = SVC(**study.best_params, class_weight='balanced', random_state=42)
    svm.fit(X_trainval, y_trainval)

    y_pred = svm.predict(X_test_norm)

    y_train_pred = svm.predict(X_train_norm)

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
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='SVM', sec=sec)

def x_boost_sequence(preprocessing='original', sec=5):
    """
    Train XGBoost classifier with hyperparameter optimization.
    
    Uses Optuna for extensive hyperparameter search including learning rate,
    tree depth, regularization parameters, and subsampling strategies.
    Uses balanced class weights for imbalanced data.
    
    Args:
        preprocessing (str): Preprocessing method ('original', 'MYMETHOD', 'IRLS')
        sec (int): Window duration in seconds (default: 5)
    
    Returns:
        None: Prints metrics and saves confusion matrix
    """
    input_path = f'/app/src/TEST/sequence_data_features_{preprocessing}_{sec}s.csv'
    data = pd.read_csv(input_path)

    # behavior mask
    #behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = ~data['behavior'].isin(behavior_to_remove)
    data = data[mask].reset_index(drop=True)

    print(data['behavior'].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = train_test(data, features=True)
    X_train_norm, X_val_norm, X_test_norm = normalize_sequence_data(X_train, X_val, X_test)

    if isinstance(X_train_norm, np.ndarray):
        X_train_norm = pd.DataFrame(X_train_norm, columns=X_train.columns)
        X_val_norm = pd.DataFrame(X_val_norm, columns=X_val.columns)
        X_test_norm = pd.DataFrame(X_test_norm, columns=X_test.columns)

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
        model.fit(X_train_norm, y_train, sample_weight=weights)
        return f1_score(y_val, model.predict(X_val_norm), average='macro')

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print(f"Best hyperparameters: {study.best_params}")

    X_trainval = pd.concat([X_train_norm, X_val_norm]).reset_index(drop=True)
    y_trainval = pd.concat([y_train, y_val]).reset_index(drop=True)
    weights_trainval = compute_sample_weight("balanced", y_trainval)
    
    xgb = XGBClassifier(**study.best_params, eval_metric='mlogloss', random_state=42, n_jobs=-1)
    xgb.fit(X_trainval, y_trainval, sample_weight=weights_trainval)
    y_pred = xgb.predict(X_test_norm)

    y_train_pred = xgb.predict(X_train_norm)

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

    cm = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plot_confusion_matrix(cm.confusion_matrix, cm.display_labels, algorithm='XGBoost', sec=sec)

def plot_confusion_matrix(cm, labels, algorithm, sec):
    """
    Plot and save confusion matrix as PDF.
    
    Args:
        cm (np.ndarray): Confusion matrix array
        labels: Class labels for axes
        algorithm (str): Algorithm name for title and filename
        sec (int): Window duration for filename
    
    Returns:
        None: Saves plot to /app/src/CLASSIFICATION/{algorithm.lower()}_confusion_matrix_{sec}.pdf
    """    
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)
    plt.title(f"{algorithm} Confusion Matrix", fontsize=16)
    plt.tight_layout()
    plt.savefig(f'/app/src/TEST/{algorithm.lower()}_confusion_matrix_{sec}.pdf')
    plt.close()

class SequenceData(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for sequence data.
    
    Handles data loading and splitting for CNN training with PyTorch Lightning.
    Converts pandas DataFrames to PyTorch TensorDatasets and provides dataloaders
    for train, validation, and test sets.
    
    Attributes:
        X (pd.DataFrame): Feature data
        y (pd.Series): Target labels
        batch_size (int): Batch size for dataloaders
        train_dataset (TensorDataset): Training data
        val_dataset (TensorDataset): Validation data
        test_dataset (TensorDataset): Test data
    """
    def __init__(self, X, y, batch_size=1):
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size

    def setup(self, stage=None):

        data = pd.DataFrame(self.X)
        data['behavior'] = self.y

        X_train, X_val, X_test, y_train, y_val, y_test = train_test(data, features=False)

        X_train = torch.from_numpy(X_train.values).float()
        X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
        y_train = torch.from_numpy(y_train.values).long()

        X_val = torch.from_numpy(X_val.values).float()
        X_val = X_val.reshape(X_val.shape[0], 1, X_val.shape[1])
        y_val = torch.from_numpy(y_val.values).long()

        X_test = torch.from_numpy(X_test.values).float()
        X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])
        y_test = torch.from_numpy(y_test.values).long()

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

class CNN_sequence_data(pl.LightningModule):
    """
    CNN model for 1D sequence classification using PyTorch Lightning.
    
    Architecture:
    - Multiple 1D convolutional layers with batch normalization
    - Max pooling for dimensionality reduction
    - Adaptive average pooling for final feature aggregation
    - Fully connected classifier head
    
    Supports balanced cross-entropy loss for imbalanced classes and includes
    metrics tracking (accuracy, balanced accuracy, F1 score, confusion matrix).
    
    Attributes:
        features (nn.Sequential): Feature extraction layers (Conv1d blocks)
        classifier (nn.Sequential): Classification head (Dense layers)
        class_weights (torch.Tensor): Class weights for balanced loss
    """
    def __init__(self, num_classes, class_weights):
        super().__init__()

        self.register_buffer('class_weights', class_weights)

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
        )'''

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
        return x'''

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

    def plot_confusion_matrix(self, cm):
        fig, ax = plt.subplots(figsize=(12, 10))
        cm_cpu = cm.cpu().numpy()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_cpu)
        disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

        plt.title("CNN Confusion Matrix", fontsize=16)
        plt.tight_layout()
        plt.savefig(f'/app/src/TEST/cnn_confusion_matrix_1s_all_classes.pdf')
        plt.close()

class ResidualBlock(nn.Module):
    """
    Residual block for 1D convolutional networks.
    
    Implements a residual connection with two convolutional layers using
    group normalization and ReLU activations. Handles channel dimension
    mismatches through 1x1 convolution projection.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Convolutional kernel size
        dilation (int): Dilation factor for convolutional kernels
        padding (int): Padding for convolutional layers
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
                
                