import numpy as np
import antropy as ant
import scipy.stats as stats
import tsfel
from scipy.signal import welch, find_peaks


# FEATURE CALCULATION FUNCTIONS:

def mean(segment):
    return np.mean(segment)

def variance(segment):
    return np.var(segment)

def kurtosis(segment):
    return stats.kurtosis(segment)

def skewness(segment):
    return stats.skew(segment)

def max_value(segment):
    return np.max(segment)

def min_value(segment):
    return np.min(segment)

def hjorth_parameters(segment):
    mobility, complexity = ant.hjorth_params(segment)
    return mobility, complexity

def percentile_features(segment):
    q25, q75 = np.percentile(segment, [25, 75])
    iqr = q75 - q25
    return iqr

def slope(segment):
    return tsfel.feature_extraction.features.slope(segment)

def wavelet_entropy(segment):
    return tsfel.feature_extraction.features.wavelet_entropy(segment)

def zero_crossings(segment):
    return tsfel.feature_extraction.features.zero_cross(segment)

def power_spectral_entropy(segment):
    return ant.spectral_entropy(segment, 100, 'fft', nperseg=min(256, len(segment)))

def permutation_entropy(segment):
    return ant.perm_entropy(segment, 3, 1)

def energy(segment):
    return np.sum(np.square(segment))

def dominant_frequency(segment):
    freqs, psd = welch(segment, 100, nperseg=min(256, len(segment)))
    idx = np.argmax(psd)
    return freqs[idx]

def var_of_derivative(segment):
    return np.var(np.diff(segment))

def ranges(segment):
    return max_value(segment) - min_value(segment)

def line_length(segment):
    return np.sum(np.abs(np.diff(segment))) / len(segment)

def number_of_peaks(segment):
    peaks, _ = find_peaks(segment)
    return len(peaks)

def peak_rate(segment, height_threshold=1.0):
    peaks, _ = find_peaks(segment, height=height_threshold)
    peak_rate = len(peaks) / len(segment)

    return peak_rate

def auc(segment, time_segment):
    x = np.asarray(time_segment)
    y = np.asarray(segment)

    return np.trapz(y, x)

def autocorrelation(segment, max_lag=50):

    normalized = segment - np.mean(segment)
    autocorrelation = np.correlate(normalized, normalized, mode='full')

    autocorrelation = autocorrelation[len(autocorrelation)//2:]

    lag_one = autocorrelation[1] if len(autocorrelation) > 1 else 0
    lag_10 = autocorrelation[10] if len(autocorrelation) > 10 else 0

    return lag_one, lag_10

