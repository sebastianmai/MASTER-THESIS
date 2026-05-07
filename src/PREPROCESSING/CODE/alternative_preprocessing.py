# file for IRLS and KONANUR preprocessing alternatives

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import trompy as tp
import statsmodels.api as sm

file_path = '/app/PREPROCESSING/PLOTS/alt_preprocessings/'

def KONANUR_preprocessing(data, cor=False):
    resulting_data = pd.DataFrame()

    for (experiment, rat) in data[['experiment_name', 'rat_identifier']].itertuples(index=False):
        if 'GCaMP6' not in experiment:
            continue
        if  '101'not in rat:
            continue
        try:
            if not cor:
                uv = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['uv'].iloc[0], copy=True)
                blue = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['blue'].iloc[0], copy=True)
                time = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['time'].iloc[0], copy=True)
                label = 'uncor'
            else:
                uv = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['uv_cor'].iloc[0], copy=True)
                blue = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['blue_cor'].iloc[0], copy=True)
                time = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['time_cor'].iloc[0], copy=True)
                label = 'cor'
        except IndexError:
            print('couldnt find data for', experiment, rat)
            continue


        dFF_new = tp.processdata(blue, uv, normalize=True, normalize_method='dFF', fs=100)
        zscore_new = tp.processdata(blue, uv, normalize=True, fs=100)

        

        if time.shape[0] != dFF_new.shape[0]:
            diff = abs(time.shape[0] - dFF_new.shape[0])

            if time.shape[0] > dFF_new.shape[0]:
                time = time[:-diff]
                blue = blue[:-diff]
            else:
                dFF_new = dFF_new[:-diff]
                zscore_new = zscore_new[:-diff]

        plt.figure(figsize=(12, 8))
        plt.subplot(3, 1, 1)
        plt.plot(time, blue, color='blue')
        plt.title('Blue Signal')
        plt.ylabel('Signal amplitude')

        plt.subplot(3, 1, 2)
        plt.plot(time, dFF_new, color='blue')
        plt.title('ΔF/F Signal')
        plt.ylabel('Signal amplitude')

        plt.subplot(3, 1, 3)
        plt.plot(time, zscore_new, color='blue')
        plt.title('Z-score Signal')
        plt.xlabel('Time (s)')
        plt.ylabel('Signal amplitude')

        plt.suptitle(f'Signal Quality — Experiment {experiment}, {rat}', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        #plt.savefig(f"{file_path}Konanur_{experiment}_{rat}_{label}.pdf", format='pdf')
        plt.close()

        temp_df = pd.DataFrame({
            'experiment_name': [experiment],
            'rat_identifier': [rat],
            'time': [time],
            'blue': [blue],
            'uv': [uv],
            'dFF': [dFF_new],
            'zscore': [zscore_new]
        })

        resulting_data = pd.concat([resulting_data, temp_df], ignore_index=True)

    return resulting_data


def IRLS_preprocessing(data, cor=False):

    resulting_data = pd.DataFrame()

    for (experiment, rat) in data[['experiment_name', 'rat_identifier']].itertuples(index=False):
        if 'GCaMP6' not in experiment:
            continue
        #if  '101'not in rat:
        #    continue
        try:
            if not cor:
                uv = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['uv'].iloc[0], copy=True)
                blue = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['blue'].iloc[0], copy=True)
                time = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['time'].iloc[0], copy=True)
                label = 'uncor'
            else:
                uv = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['uv_cor'].iloc[0], copy=True)
                blue = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['blue_cor'].iloc[0], copy=True)
                time = np.array(data[(data['experiment_name'] == experiment) & (data['rat_identifier'] == rat)]['time_cor'].iloc[0], copy=True)
                label = 'cor'
        except IndexError:
            print('couldnt find data for', experiment, rat)
            continue

        X = sm.add_constant(uv)
        model = sm.RLM(blue, X, M=sm.robust.norms.TukeyBiweight())
        res = model.fit()

        fitted_values = res.fittedvalues

        dFF_new = (blue - fitted_values) / fitted_values
        zscore_new = (blue - np.mean(fitted_values)) / np.std(fitted_values)


        plt.figure(figsize=(12, 8))
        plt.subplot(3, 1, 1)
        plt.plot(time, blue, color='blue')
        plt.title('Blue Signal')
        plt.ylabel('Signal amplitude')

        plt.subplot(3, 1, 2)
        plt.plot(time, dFF_new, color='blue')
        plt.title('ΔF/F Signal')
        plt.ylabel('Signal amplitude')

        plt.subplot(3, 1, 3)
        plt.plot(time, zscore_new, color='blue')
        plt.title('Z-score Signal')
        plt.xlabel('Time (s)')
        plt.ylabel('Signal amplitude')

        plt.suptitle(f'Signal Quality — Experiment {experiment}, {rat}', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        #plt.savefig(f"{file_path}IRLS_{experiment}_{rat}_{label}.pdf", format='pdf')
        plt.close()

        temp_df = pd.DataFrame({
            'experiment_name': [experiment],
            'rat_identifier': [rat],
            'time': [time],
            'blue': [blue],
            'uv': [uv],
            'dFF': [dFF_new],
            'zscore': [zscore_new]
        })

        resulting_data = pd.concat([resulting_data, temp_df], ignore_index=True)

    return resulting_data
