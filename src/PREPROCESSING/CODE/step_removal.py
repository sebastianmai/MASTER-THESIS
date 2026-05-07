import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def steps(data) -> pd.DataFrame:
    '''
    Remove steps from the signal data.
    
    Args:
        data (pd.DataFrame): DataFrame containing signal data with columns 'experiment_name', 'rat_identifier', 'uv', 'blue', and 'time', and thier corrected variants.

    Returns:
        pd.DataFrame: DataFrame with steps removed from the signals. These include experiment name, rat identifier, time, blue, uv, dff, and zscore.
    '''

    resulting_data = pd.DataFrame()

    for (experiment, rat) in data[['experiment_name', 'rat_identifier']].itertuples(index=False):
        if 'GCaMP6' not in experiment:
            continue
        #if  '101'not in rat:
        #    continue
        try:
            uv = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['uv'].iloc[0], copy=True)
            blue = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['blue'].iloc[0], copy=True)
            time = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['time'].iloc[0], copy=True)
        except IndexError:
            print('couldnt find data for', experiment, rat)
            continue

        min_len = min(len(uv), len(blue), len(time))
        uv = uv[:min_len]
        blue = blue[:min_len]
        time = time[:min_len]

        factor = np.sum(blue * uv) / np.sum(blue ** 2)
        uv_corr = uv * (-1 * (1 / factor))
        signal = blue + uv_corr

        removed = remove_steps(signal)

        zscore = recalculate_dFF_zscore(removed)
        
        plt.figure(figsize=(12, 6))
        #plt.plot(time, uv_corr, label='UV Signal')
        #plt.plot(time, uv, label='Blue Signal', alpha=0.7)
        #plt.plot(time, blue, label='Blue Signal', alpha=0.2)
        #plt.plot(time, signal, label='Corrected Signal', alpha=0.8)
        plt.plot(time, removed, label='Step Removed Signal', alpha=0.2)
        plt.plot(time, zscore, label='Z-Score Signal', alpha=0.8)

        plt.xlabel('Time')
        plt.ylabel('Signal Amplitude')
        plt.title('UV Signal Over Time')
        plt.legend()
        plt.close()
        #plt.savefig(f'/app/PREPROCESSING/PLOTS/removed_steps/uv_signal_experiment_{experiment}_rat_{rat}.pdf', format='pdf')

        temp_df = pd.DataFrame({
            'experiment_name': [experiment],
            'rat_identifier': [rat],
            'time': [time],
            'blue': [blue],
            'uv': [uv],
            'dFF': [signal],
            'zscore': [zscore]
        })

        resulting_data = pd.concat([resulting_data, temp_df], ignore_index=True)

    return resulting_data

def remove_steps(data) -> np.ndarray:
    '''
    Remove steps from the signal data based on statistical thresholds.

    Args:
        data (np.ndarray): Array containing the signal data.
    
    Returns:
        np.ndarray: Array with steps removed (set to NaN).
    '''

    data = data.copy()

    std = np.std(data)
    mean = np.mean(data)
    threshold_up = mean + 6 * std
    threshold_down = mean - 4 * std

    data[(data > threshold_up) | (data < threshold_down)] = np.nan
    return data

def recalculate_dFF_zscore(data):
    '''
    Recalculate the z-score of the signal data.

    Args:
        data (np.ndarray): Array containing the signal data.
        
    Returns:
        np.ndarray: Array containing the z-score of the signal data.
    '''

    zall = []
    zb = np.nanmean(data)
    zsd = np.nanstd(data)
    zall.append((data - zb)/zsd)

    zscore = np.mean(zall, axis=0)

    return zscore


