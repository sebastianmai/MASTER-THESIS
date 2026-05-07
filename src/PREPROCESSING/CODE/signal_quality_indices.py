import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt

def whole_signal_quality_index(data):

    SQI = pd.DataFrame()

    for (experiment, rat) in data[['experiment_name', 'rat_identifier']].itertuples(index=False):
        #print('Processing:', experiment, rat)

        signal_data = data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]

        if signal_data.empty:
            continue
        
        if '101' not in rat:
            continue
        
        if signal_data.columns.str.contains('_cor').any():
            cor = True
            time = signal_data['time_cor'].iloc[0]
            blue = signal_data['blue_cor'].iloc[0]
            dFF = signal_data['dFF_cor'].iloc[0]
            zscore = signal_data['zscore_cor'].iloc[0]

            print('Using corrected data for', experiment, rat)
        else:
            cor = False
            time = signal_data['time'].iloc[0]
            blue = signal_data['blue'].iloc[0]
            dFF = signal_data['dFF'].iloc[0]
            zscore = signal_data['zscore'].iloc[0]

        # CHATGPT PLOTTING FUNCTION
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        titles = ['Blue Signal', 'ΔF/F Signal', 'Z-score Signal']
        signals = [blue, dFF, zscore]

        for ax, sig, title in zip(axes, signals, titles):
            ax.plot(time, sig, linewidth=1.2)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, linestyle='--', alpha=0.6)

        axes[-1].set_xlabel('Time (s)', fontsize=11)
        fig.supylabel('Signal amplitude', fontsize=11)
        fig.suptitle(f'Signal Quality — Experiment {experiment}, Rat {rat}', fontsize=14, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        #plt.savefig(f"/app/PREPROCESSING/PLOTS/removed_steps/signal_quality_experiment_{experiment}_rat_{rat}_{'cor' if cor else 'uncor'}.pdf", format='pdf')
        plt.close(fig)


        crest_factor_blue = crest_factor_test(blue)
        crest_factor_dFF = crest_factor_test(dFF)
        crest_factor_zscore = crest_factor_test(zscore)

        slide_blue = slide_detect_anomalies(blue)
        slide_dFF = slide_detect_anomalies(dFF)
        slide_zscore = slide_detect_anomalies(zscore)

        adf_blue = adfuller_test(blue)
        adf_dFF = adfuller_test(dFF)
        adf_zscore = adfuller_test(zscore)
        #adf_blue = None
        #adf_dFF = None
        #adf_zscore = None

        print('Experiment:', experiment, 'Rat:', rat, 'Corrected:', cor)
        print('Crest Factors:', crest_factor_blue, crest_factor_dFF, crest_factor_zscore)
        print('Slide detect:', slide_blue, slide_dFF, slide_zscore)
        print('ADF Results:', adf_blue, adf_dFF, adf_zscore)

        temp_df = pd.DataFrame({
            'experiment_name': [experiment],
            'rat_identifier': [rat],
            'crest_factor_blue': [crest_factor_blue],
            'crest_factor_dFF': [crest_factor_dFF],
            'crest_factor_zscore': [crest_factor_zscore],
            'adf_blue': [adf_blue],
            'adf_dFF': [adf_dFF],
            'adf_zscore': [adf_zscore]
        })

        SQI = pd.concat([SQI, temp_df], ignore_index=True)

    return SQI

def adfuller_test(data, max_points=10000) -> bool:
    """
    Perform the Augmented Dickey-Fuller (ADF) test to check if a signal is stationary.

    Args:
        data (list or array-like): The signal data to be tested.
    
    Returns:
        bool: True if the signal is stationary, False otherwise.
    """
    data = np.array(data)
    data = data[~np.isnan(data)]

    if len(data) > max_points:
        step = len(data) // max_points
        data = data[::step]

    res = adfuller(data, regression='ct')

    '''print(f"ADF Statistic: {res[0]}")
    print(f"p-value: {res[1]}")
    print(f"# Lags Used: {res[2]}")
    print(f"# Observations: {res[3]}")
    print(f"Critical Values: {res[4]}")'''

    if res[1] < 0.05:
        #print("The signal is stationary (reject H0)")
        return True
    #print("The signal is non-stationary (fail to reject H0)")
    return False

def crest_factor_test(data) -> float:
    abs_signal = np.abs(data)
    peak_max = np.nanmax(abs_signal)
    peak_min = np.nanmin(abs_signal)
    peak = max(peak_max, abs(peak_min))

    rms_val = np.sqrt(np.nanmean(data**2))

    crest_factor = peak / rms_val

    return crest_factor

def slide_detect_anomalies(data) -> int:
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
    max_win = np.max(window)
    min_win = np.min(window)
    window_range = max_win - min_win

    if window_range > scale * 3:
        return True
    return False