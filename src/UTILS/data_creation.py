"""Utilities for behavior data creation and processing.

This module provides helper functions for cleaning and labeling behavior data,
including removing unwanted behavior entries and retrieving behavior labels
at specific timestamps. It integrates neuroimaging signal data (calcium imaging,
GCaMP6) with behavioral annotations to create feature vectors for machine
learning tasks.

Module Overview:
    The module is designed to process calcium imaging data synchronized with
    behavioral timestamps. It handles:
    - Cleaning behavioral annotations by removing non-behavior entries
    - Segmenting continuous calcium imaging data based on behavioral state changes
    - Computing behavioral segments and extracting calcium imaging features
    - Encoding behaviors for classification tasks
    
    The pipeline expects:
    - Behavior data: nested dictionary with structure {cop_id: {rat_id: {Start: {...}, End: {...}}}}
    - Signal data: pandas DataFrame with calcium imaging signals and metadata
    
    Output:
    - DataFrame with behavioral segments, raw data, and encoded labels
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

from UTILS.feature_calc import *


def remove_duplicated_behaviors(behavior_data):
    """Remove entries from behavior annotations that are not true behaviors.

    This function removes keys that contain the substrings 'Start', 'MB',
    'End' or 'Single' from the nested behavior dictionary structure.

    Args:
        behavior_data: nested dict mapping cop -> rat -> {'Start':..., 'End':...}
    """
    for cop in behavior_data:
        for rat in behavior_data[cop]:
            keys_to_remove = set()

            list_to_remove = ["Start", "MB", "End", "Single"]

            for behavior_type in behavior_data[cop][rat]['Start'].keys():
                if any(keyword in behavior_type for keyword in list_to_remove):
                    keys_to_remove.add(behavior_type)

            for behavior_type in behavior_data[cop][rat]['End'].keys():
                if any(keyword in behavior_type for keyword in list_to_remove):
                    keys_to_remove.add(behavior_type)
                
            for key in keys_to_remove:
                behavior_data[cop][rat]['Start'].pop(key, None)
                behavior_data[cop][rat]['End'].pop(key, None)

def get_behavior(start, end, time):
    """
    Get the behavior occurring at a specific time point.
    
    Args:
        start (dict): Dictionary of behavior names to lists of start times
        end (dict): Dictionary of behavior names to lists of end times
        time (float): Time point to query
    
    Returns:
        str: Behavior name at the given time, or 'base' if no behavior is active
    """
    for b in start.keys():
        starts = start[b]
        ends = end[b]

        for s, e in zip(starts, ends):
            if s <= time <= e:
                return b
    return 'base'

def iterations(behavior_data, signal_data, preprocessing):
    """Process calcium imaging data segmented by behavioral annotations.
    
    Main processing pipeline that integrates behavioral annotations with
    calcium imaging signals to create behavioral segments with corresponding
    neural data. The function:
    1. Cleans behavior annotations
    2. Filters signal data based on preprocessing method
    3. Segments continuous signal based on behavioral state changes
    4. Extracts and labels each segment with its corresponding behavior
    5. Encodes behaviors numerically for classification tasks
    
    Args:
        behavior_data (dict): Nested dictionary of behavioral annotations.
            Structure: {cop_id: {rat_id: {'Start': {behavior: [times]},
                                          'End': {behavior: [times]}}}}
            Example:
                {1: {'rat_1': {'Start': {'Mount': [1.0, 5.0], ...},
                               'End': {'Mount': [3.0, 7.0], ...}},
                     'rat_2': {...}},
                 2: {...}}
        
        signal_data (pd.DataFrame): Calcium imaging signals with metadata.
            Required columns:
                - 'experiment_name': str, format 'dict_dFF_GCaMP6_COP_{cop_id}'
                - 'rat_identifier': str, rat ID matching behavior_data
                - 'zscore_cor': array-like, normalized calcium signal
                - 'time_cor': array-like, timestamps in seconds
            Columns to drop:
                - Always: 'blue', 'uv', 'dFF'
                - If preprocessing not in ['MYMETHOD', 'IRLS']:
                  'zscore', 'time', 'blue_cor', 'uv_cor', 'dFF_cor'
        
        preprocessing (str): Preprocessing method identifier. Affects which
            columns are removed from signal_data.
            Valid values: 'MYMETHOD', 'IRLS', 'original' (or other)
    
    Returns:
        pd.DataFrame: DataFrame with behavioral segments and encoded labels.
            Columns:
                - 'data': list, raw calcium signal values for the segment
                - 'behavior': str, behavior label (e.g., 'Mount', 'base')
                - 'rat': str, rat identifier
                - 'cop': str/int, copulation/experiment ID
                - 'behavior_encoded': int, numerically encoded behavior
            
            One row per behavioral segment.
    """

    remove_duplicated_behaviors(behavior_data)

    if preprocessing == 'MYMETHOD' or preprocessing == 'IRLS':
        signal_data = signal_data.drop(['blue', 'uv', 'dFF'], axis=1)
    else:
        signal_data = signal_data.drop(['blue', 'uv', 'dFF', 'zscore', 'time', 'blue_cor', 'uv_cor', 'dFF_cor'], axis=1)

    result = pd.DataFrame()

    for cop in behavior_data:
        for rat in behavior_data[cop]:
            name = f'dict_dFF_GCaMP6_COP_{cop}'
            
            mask = (signal_data['experiment_name'] == name) & (signal_data['rat_identifier'] == rat)
            data = signal_data[mask]
            zscore = data['zscore_cor'].iloc[0]
            time = data['time_cor'].iloc[0]

            start = behavior_data[cop][rat]['Start']
            end = behavior_data[cop][rat]['End']

            previous_beh = 'base'
            previous_idx = 0

            segments = []

            for idx in range(len(time)):
                t = time[idx]

                behavior = get_behavior(start, end, t)

                if behavior != previous_beh:
                    
                    segments.append({'behavior': previous_beh, 'start_idx': previous_idx, 'end_idx': idx - 1, 'time_start': time[previous_idx], 'time_end': time[idx - 1]})

                    previous_beh = behavior
                    previous_idx = idx

            segments.append({'behavior': previous_beh, 'start_idx': previous_idx, 'end_idx': len(time) - 1, 'time_start': time[previous_idx], 'time_end': time[len(time) - 1]})


            for segment in segments:
                segment_data = zscore[segment['start_idx']:segment['end_idx']+1]

                if len(segment_data) < 4:
                    continue
                
                if np.all(np.isnan(segment_data)):
                    continue

                mobility, complexity = hjorth_parameters(segment_data)
                lag1_ac = autocorrelation(segment_data)[0]
                lag10_ac = autocorrelation(segment_data)[1]

                # needs to be commented out for predictive task
                '''data_segments = {
                    'mean': [mean(segment_data)],
                    'variance': [variance(segment_data)],
                    'kurtosis': [kurtosis(segment_data)],
                    'skewness': [skewness(segment_data)],
                    'max_value': [max_value(segment_data)],
                    'min_value': [min_value(segment_data)],
                    'hjorth_mobility': [mobility],
                    'hjorth_complexity': [complexity],
                    'iqr': [percentile_features(segment_data)],
                    'slope': [slope(segment_data)],
                    'wavelet_entropy': [wavelet_entropy(segment_data)],
                    'zero_crossings': [zero_crossings(segment_data)],
                    'power_spectral_entropy': [power_spectral_entropy(segment_data)],
                    'permutation_entropy': [permutation_entropy(segment_data)],
                    'energy': [energy(segment_data)],
                    'dominant_frequency': [dominant_frequency(segment_data)],
                    'var_of_derivative': [var_of_derivative(segment_data)],
                    'range': [ranges(segment_data)],
                    'line_length': [line_length(segment_data)],
                    'number_of_peaks': [number_of_peaks(segment_data)],
                    'peak_rate': [peak_rate(segment_data)],
                    'auc': [auc(segment_data, time[segment['start_idx']:segment['end_idx']+1])],
                    'lag1_autocorrelation': [lag1_ac],
                    'lag10_autocorrelation': [lag10_ac],
                    'behavior': [segment['behavior']]
                }
                '''
                data_segments = {
                    'data': [segment_data.tolist()],
                    'behavior': [segment['behavior']],
                    'rat': [rat],
                    'cop': [cop]
                }
                
                segment_df = pd.DataFrame.from_dict(data_segments)
                result = pd.concat([result, segment_df], ignore_index=True)

    le = LabelEncoder()
    result['behavior_encoded'] = le.fit_transform(result['behavior'])   

    return result 