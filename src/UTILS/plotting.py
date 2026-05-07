"""Plotting utilities for exploratory visualization and analysis.

This module provides helper functions that generate publication-ready plots for
selected experiment/rat pairs and save them as PDF files under
`/app/src/CLASSIFICATION/FINAL_PLOTS/`.

Notes:
- Most functions filter data to a hardcoded experiment (`dict_dFF_GCaMP6_COP_1`)
    and rat (`103COP1`).
- Input `signal_data` is expected to contain columns such as:
    `experiment_name`, `rat_identifier`, `time`, `uv`, and `blue`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit

def plot_for_steps(signal_data):
    """Plot full UV/Blue signals and a zoomed temporal window.

    Args:
        signal_data: DataFrame containing experiment metadata and signal traces.

    Side Effects:
        - Displays a 2-panel figure.
        - Writes PDF output to:
          `/app/src/CLASSIFICATION/FINAL_PLOTS/signal_plot_cop1_rat103.pdf`.
    """
    experiment = 'dict_dFF_GCaMP6_COP_1'
    rat = '103COP1'

    mask = (signal_data['experiment_name'] == experiment) & (signal_data['rat_identifier'] == rat)
    filtered_data = signal_data[mask]

    print(filtered_data.columns)

    time = filtered_data['time'].iloc[0]
    uv = filtered_data['uv'].iloc[0]
    blue = filtered_data['blue'].iloc[0]

    fig, ax = plt.subplots(2, 1, figsize=(12, 10))
    ax[0].plot(time, uv, label='UV Signal', color='purple')
    ax[0].plot(time, blue, label='Blue Signal', color='blue')
    ax[0].set_xlabel('Time (s)')
    ax[0].set_ylabel('Signal Intensity')
    ax[0].set_title(f'Signal Data for copulation 1 for rat 103')
    ax[0].legend()
    ax[0].grid()
    ax[0].axvspan(1800, 2200, color='lightgray', alpha=0.5, label='zoomed region')
    ax[0].axvline(1800, color='red', linestyle='--', label='start zoom', alpha=0.5)
    ax[0].axvline(2200, color='red', linestyle='--', label='end zoom', alpha=0.5)

    mask = (time >= 1800) & (time <= 2200)
    time_zoom = time[mask]
    uv_zoom = uv[mask]
    blue_zoom = blue[mask]

    ax[1].plot(time_zoom, uv_zoom, label='UV Signal', color='purple')
    ax[1].plot(time_zoom, blue_zoom, label='Blue Signal', color='blue')
    ax[1].set_xlabel('Time (s)')
    ax[1].set_ylabel('Signal Intensity')
    ax[1].set_title(f'Zoomed Signal Data for copulation 1 for rat 103 (1800s to 2200s)')
    ax[1].legend()
    ax[1].grid()

    plt.tight_layout()
    plt.savefig('/app/src/TEST/signal_plot_cop1_rat103.pdf', format='pdf')
    plt.show()

def plot_for_expontential_fit(signal_data):
    """Fit and plot an exponential decay curve for the blue signal.

    Uses a 3-parameter model: $A e^{-kt} + C$.

    Args:
        signal_data: DataFrame containing experiment metadata and signal traces.

    Side Effects:
        - Displays fit results.
        - Writes PDF output to:
          `/app/src/CLASSIFICATION/FINAL_PLOTS/exp_fit_cop1_rat103.pdf`.
    """
    experiment = 'dict_dFF_GCaMP6_COP_1'
    rat = '103COP1'

    mask = (signal_data['experiment_name'] == experiment) & (signal_data['rat_identifier'] == rat)
    filtered_data = signal_data[mask]

    print(filtered_data.columns)

    time = filtered_data['time'].iloc[0]
    blue = filtered_data['blue'].iloc[0]

    def exp_decay(t, A, k, C):
        return A * np.exp(-k * t) + C

    popt, _ = curve_fit(exp_decay, time, blue, maxfev=10000)

    fit_curve = exp_decay(time, *popt)

    plt.figure(figsize=(10,5))
    plt.plot(time, blue, alpha=0.7, label="Raw Blue", color='blue')
    plt.plot(time, fit_curve, 'r', linewidth=2, label="Exponential Fit")
    plt.xlabel("Time (s)")
    plt.ylabel("Signal Intensity")
    plt.title("Photobleaching Exponential Fit")
    plt.legend()
    plt.grid()
    plt.savefig('/app/src/TEST/exp_fit_cop1_rat103.pdf', format='pdf')
    plt.show()

def plot_for_frequency():
    """Compute and plot FFT power spectrum for the blue signal.

    Notes:
        This function currently reads `signal_data` from outer scope rather than
        receiving it as an argument.

    Side Effects:
        - Displays frequency-domain plot.
        - Writes PDF output to:
          `/app/src/CLASSIFICATION/FINAL_PLOTS/power_spectrum_cop1_rat103.pdf`.
    """
    experiment = 'dict_dFF_GCaMP6_COP_1'
    rat = '103COP1'

    mask = (signal_data['experiment_name'] == experiment) & (signal_data['rat_identifier'] == rat)
    filtered_data = signal_data[mask]

    print(filtered_data.columns)

    time = filtered_data['time'].iloc[0]
    blue = filtered_data['blue'].iloc[0]

    fs = 100

    n = len(blue)
    fft_vals = np.fft.rfft(blue)
    fft_freq = np.fft.rfftfreq(n, d=1/fs)

    plt.figure(figsize=(8,5))
    plt.plot(fft_freq, np.abs(fft_vals), color='blue')
    plt.ylim(0, 4)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power")
    plt.title("FFT Power Spectrum")
    plt.grid()
    plt.show()
    plt.savefig('/app/src/TEST/power_spectrum_cop1_rat103.pdf', format='pdf')

def plot_transition_matrix():
    """Build and plot a behavioral transition count matrix as a heatmap.

    Loads encoded behavior labels from the processed dataset and counts
    transitions from class $i$ to class $j$ across consecutive rows.

    Side Effects:
        - Saves a heatmap figure to:
          `/app/src/CLASSIFICATION/FINAL_PLOTS/transition_matrix.pdf`.
    """
    input_path = f'/app/src/TEST/DATA/processed_data_original.csv'
    data = pd.read_csv(input_path)

    labels = data['behavior_encoded']
    uniques = len(np.unique(labels))

    real_label = data[['behavior_encoded', 'behavior']].drop_duplicates(ignore_index=True).sort_values(by=['behavior_encoded'], ignore_index=True)

    matrix = [[0]*uniques for _ in range(uniques)]

    for i in range(len(labels)-1):
        from_class, to_class = labels[i], labels[i+1]

        matrix[from_class][to_class] += 1

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        matrix,
        cmap='coolwarm',
        annot=True,
        fmt='d',
        linewidths=0.5,
        linecolor='white',
        annot_kws={'size': 10},
        square=True,
        cbar_kws={'shrink': 0.8, 'label': 'Count'},
        ax=ax,
    )

    list_labels = []

    for item in ax.get_xticklabels():
        text = int(item.get_text())
        list_labels.append(real_label['behavior'].iloc[text])

    ax.set_title('Behavioral Transition Matrix', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('To Behavior', fontsize=12, labelpad=10, fontweight='bold')
    ax.set_ylabel('From Behavior', fontsize=12, labelpad=10, fontweight='bold')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.set_xticklabels(list_labels, rotation=45, ha='left', fontsize=10)
    ax.set_yticklabels(list_labels, rotation=0, fontsize=10)

    fig.tight_layout()
    fig.savefig('/app/src/TEST/transition_matrix.pdf', format='pdf')


