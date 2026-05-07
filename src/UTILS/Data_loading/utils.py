"""Utility helpers for signal loading, quick diagnostics, and quality checks.

This module contains small, reusable functions used across loading and
preprocessing workflows, including stationarity checks and anomaly heuristics.
"""

import os 
from statsmodels.tsa.stattools import adfuller
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, butter, filtfilt
import numpy as np
from scipy import stats

def check_file(file_path) -> bool:
    """
    Check if the provided file path is a valid directory.

    Args:
        file_path (str): The path to check.

    Returns:
        bool: True if the path is a valid directory, False otherwise.
    """

    if os.path.isdir(file_path):
        return True
    else:
        return False

def get_n_experiments(data, n):
    """
    Split the data into n experiments.

    Args:
        data (list or array-like): The data to be split.
        n (int): The number of experiments.
    Returns:
        pd.DataFrame: A DataFrame containing the first n experiments of the data.
    """

    df = pd.DataFrame()

    for index, row in data.iterrows():
        if index < n:
            df = pd.concat([df, row.to_frame().T], ignore_index=True)
        else:
            break
    return df

def check_signal_adf(data) -> bool:
    """
    Perform the Augmented Dickey-Fuller (ADF) test to check if a signal is stationary.

    Args:
        data (list or array-like): The signal data to be tested.
    
    Returns:
        bool: True if the signal is stationary, False otherwise.
    """

    res = adfuller(data, regression='ct')

    print(f"ADF Statistic: {res[0]}")
    print(f"p-value: {res[1]}")
    print(f"# Lags Used: {res[2]}")
    print(f"# Observations: {res[3]}")
    print(f"Critical Values: {res[4]}")

    if res[1] < 0.05:
        print("The signal is stationary (reject H0)")
        return True
    print("The signal is non-stationary (fail to reject H0)")
    return False

def whole_signal_quality_index(data):
    """Run quick signal-quality diagnostics for a fixed experiment/rat pair.

    The function plots raw and corrected signals and computes simple quality
    statistics such as crest factor and anomaly counts.

    Args:
        data: DataFrame containing experiment metadata and signal arrays.
    """
    for i in range(1, 2):
        experiment_name = f'dict_dFF_GCaMP6_COP_{i}'
        rat_identifier = f'101COP{i}'

        signal_data = data[(data['experiment_name'] == experiment_name) & (data['rat_identifier'] == rat_identifier)]
        
        if signal_data.empty:
            continue
        
        time = signal_data['time'].iloc[0]
        blue = signal_data['blue'].iloc[0]
        dFF = signal_data['dFF'].iloc[0]
        zscore = signal_data['zscore'].iloc[0]

        plot_single_experiment(blue, time, signal_type=f'blue{i}')
        plot_single_experiment(dFF, time, signal_type=f'dFF{i}')

        time_cor = signal_data['time_cor'].iloc[0]
        blue_cor = signal_data['blue_cor'].iloc[0]
        dFF_cor = signal_data['dFF_cor'].iloc[0]
        zscore_cor = signal_data['zscore_cor'].iloc[0]

        plot_single_experiment(blue_cor, time_cor, signal_type=f'blue_cor{i}')
        plot_single_experiment(dFF_cor, time_cor, signal_type=f'dFF_cor{i}')

        crest_factor = calculate_crestfactor(blue, signal_type='blue')
        crest_factor_dff = calculate_crestfactor(dFF, signal_type='dFF')
        crest_factor_zscore = calculate_crestfactor(zscore, signal_type='zscore')
        crest_factor_cor = calculate_crestfactor(blue_cor, signal_type='blue_cor')
        crest_factor_dff_cor = calculate_crestfactor(dFF_cor, signal_type='dFF_cor')
        crest_factor_zscore_cor = calculate_crestfactor(zscore_cor, signal_type='zscore_cor')

        count_blue = slide_detect_anomalies(blue)
        count_dff = slide_detect_anomalies(dFF)
        count_zscore = slide_detect_anomalies(zscore)
        count_blue_cor = slide_detect_anomalies(blue_cor)
        count_dff_cor = slide_detect_anomalies(dFF_cor)
        count_zscore_cor = slide_detect_anomalies(zscore_cor)
        print(count_blue, count_dff, count_zscore, count_blue_cor, count_dff_cor, count_zscore_cor)

def slide_detect_anomalies(data) -> int:
    """Count anomalous windows in a signal using fixed-size sliding windows.

    Args:
        data: One-dimensional signal values.

    Returns:
        Number of windows flagged as anomalous.
    """
    windowsize = 20
    step = 20

    scale = np.std(data)
    count = 0

    for start in range(0, len(data) - windowsize, step):
        window = data[start:start + windowsize]
        if detect_anomaly(window, scale):
            count += 1
    return count


def detect_anomaly(window, scale) -> bool:
    """Flag a window as anomalous based on its peak-to-peak range.

    A window is marked anomalous if its range exceeds three times the
    provided scale.

    Args:
        window: Sequence of samples in the current window.
        scale: Reference scale, typically based on signal standard deviation.

    Returns:
        True if the window exceeds the threshold, else False.
    """
    max_win = np.max(window)
    min_win = np.min(window)
    window_range = max_win - min_win

    if window_range > scale * 3:
        return True
    return False

def calculate_crestfactor(data, signal_type):
    """Compute and print crest factor for a signal.

    Crest factor is defined as peak amplitude divided by RMS value.

    Args:
        data: One-dimensional signal values.
        signal_type: Label for the signal (currently informational only).

    Returns:
        Crest factor value as a float.
    """
    data = data
    abs_blue = np.abs(data)
    peak_max = np.max(abs_blue)
    peak_min = np.min(abs_blue)
    peak = max(peak_max, abs(peak_min))

    rms_val = np.sqrt(np.mean(data**2))

    crest_factor = peak / rms_val

    print(crest_factor)

    return crest_factor
