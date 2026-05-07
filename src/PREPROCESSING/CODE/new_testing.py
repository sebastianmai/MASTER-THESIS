import numpy as np
import matplotlib.pyplot as plt
import ruptures as rpt
import pandas as pd

def test_step_reduction(data):
    for i in range(3, 4):
        experiment_name = f'dict_dFF_GCaMP6_COP_{i}'
        rat_identifier = f'101COP{i}'

        signal_data = data[(data['experiment_name'] == experiment_name) & (data['rat_identifier'] == rat_identifier)]
        
        if signal_data.empty:
            continue

        print(f"Testing step reduction for Experiment: {experiment_name}, Rat: {rat_identifier}")
        time = signal_data['time'].iloc[0]
        blue = signal_data['blue'].iloc[0]
        df = pd.DataFrame({'blue': blue})
        df.to_csv(f'/app/PREPROCESSING/PLOTS/original_input_{experiment_name}.csv', index=False)
        df = pd.DataFrame({'time': time})
        df.to_csv(f'/app/PREPROCESSING/PLOTS/original_time_{experiment_name}.csv', index=False)

        signal_diff = np.diff(blue)
        abs_diff = np.abs(signal_diff)

        threshold = np.mean(abs_diff) + 8 * np.std(abs_diff)
        points_of_change = np.where(abs_diff > threshold)[0] + 1

        # Buffering detected points
        buffer_size = 0
        n_points = len(blue)

        if len(points_of_change) == 0:
            print("No significant points detected.")
            continue

        gaps = np.diff(points_of_change)
        split_idx = np.where(gaps > 10000)[0] + 1

        groups = np.split(points_of_change, split_idx)

        if len(groups) == 1:
            print(points_of_change[-1])
            end = points_of_change[-1] + buffer_size
            ranges = [(0, end)]
        else:
            ranges = []
            for g in groups:
                start = max(g[0] - buffer_size, 0)
                end   = min(g[-1] + buffer_size, n_points - 1)
                ranges.append((start, end))
        
        print(ranges)
        corrected_blue = blue.copy()
        
        # === STEP CORRECTION ===
        corrected_blue = blue.copy()
        
        # Get reference baseline from good regions
        good_mask = np.ones(n_points, dtype=bool)
        for start, end in ranges:
            good_mask[start:end+1] = False
        
        good_indices = np.where(good_mask)[0]
        
        if len(good_indices) > 0:
            reference_baseline = np.median(blue[good_indices])
        else:
            # If no good regions, use overall median
            reference_baseline = np.median(blue)
        
        print(f"Reference baseline: {reference_baseline:.2f}")
        
        # For each bad range, fit polynomial and shift
        for start, end in ranges:
            region_length = end - start + 1
            
            # Fit polynomial to this region to capture internal steps/trends
            x_region = np.arange(region_length)
            poly_degree = min(5, region_length // 100)  # Adaptive degree
            
            if region_length > poly_degree + 1:
                coeffs = np.polyfit(x_region, blue[start:end+1], poly_degree)
                poly_baseline = np.polyval(coeffs, x_region)
                
                # Remove the polynomial trend
                detrended = blue[start:end+1] - poly_baseline
                
                # Shift to reference baseline
                corrected_blue[start:end+1] = detrended + reference_baseline
            else:
                # Too short, just shift by median
                region_median = np.median(blue[start:end+1])
                step_offset = reference_baseline - region_median
                corrected_blue[start:end+1] = blue[start:end+1] + step_offset
            
            print(f"Range {start}-{end}: length={region_length}, poly_degree={poly_degree}")
        
        # === PLOTTING ===
        plt.figure(figsize=(10, 6))
        plt.plot(blue, label='Original', alpha=0.5)
        plt.plot(corrected_blue, label='Corrected', alpha=0.8)
        plt.axhline(reference_baseline, color='g', linestyle='--', label='Reference baseline', alpha=0.5)
        plt.scatter(points_of_change, blue[points_of_change], color='r', label='Detected spikes', s=10)
        for range_start, range_end in ranges:
            plt.axvspan(range_start, range_end, color='y', alpha=0.3)
        plt.legend()
        plt.savefig(f'/app/PREPROCESSING/PLOTS/baseline_correction_{experiment_name}.pdf', format='pdf')
        plt.close()