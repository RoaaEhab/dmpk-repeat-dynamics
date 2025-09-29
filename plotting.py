import matplotlib.pyplot as plt
import json
import os
import numpy as np

# Create 'figures' folder if it doesn't exist
figures_dir = "figures"
if not os.path.exists(figures_dir):
    os.makedirs(figures_dir)

# Load results from file
with open("analysis_results.json", "r") as f:
    results = json.load(f)

# Function to create fit plots
def plot_fit(x, y, result, title, filename, label_obs='Observed log10(Frequency)', label_fit='Exponential Decay Fit'):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, color='red', label=label_obs)
    plt.plot(x, result['intercept'] + result['slope'] * x, 'b-', label=label_fit)
    plt.xlabel('CTG Repeat Length')
    plt.ylabel('log10(Allele Frequency)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, filename))
    plt.close()

# Function to create prediction plots
def plot_prediction(x, y_obs, y_pred, title, filename, label_obs='Observed', label_pred='Predicted'):
    x = np.array(x, dtype=float)
    y_obs = np.array(y_obs, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y_obs, color='green', label=label_obs)
    plt.plot(x, y_pred, 'g--', label=label_pred)
    plt.xlabel('CTG Repeat Length')
    plt.ylabel('log10(Allele Frequency)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, filename))
    plt.close()

# Function to create optimization comparison plot
def plot_optimization(x, observed_log, expected, title, filename):
    x = np.array(x, dtype=float)
    observed_log = np.array(observed_log, dtype=float)
    expected = np.array(expected, dtype=float)
    # Convert observed log10 frequencies back to original scale
    observed = 10 ** observed_log
    plt.figure(figsize=(10, 6))
    plt.bar(x, observed, width=1, label='Observed', alpha=0.7)
    plt.plot(x, expected, 'r-', label='Expected from Best Slope')
    plt.xlabel('CTG Repeat Length')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, filename))
    plt.close()

# Plot fits
plot_fit(results["first_fit"]["x"], results["first_fit"]["y"], results["first_fit"]["result"], 
         'First Decay Fit (after peak at 5, 6-11 CTG)', results["first_fit"]["filename"])
plot_fit(results["second_fit"]["x"], results["second_fit"]["y"], results["second_fit"]["result"], 
         'Second Decay Fit (after peak at 12, 13-20 CTG)', results["second_fit"]["filename"])
plot_fit(results["third_fit"]["x"], results["third_fit"]["y"], results["third_fit"]["result"], 
         'Third Decay Fit (after peak at 21, 22-40 CTG)', results["third_fit"]["filename"])
plot_fit(results["combined_fit"]["x"], results["combined_fit"]["y"], results["combined_fit"]["result"], 
         'Combined Second + Third Decay Fit (13-40 CTG)', results["combined_fit"]["filename"])

# Plot predictions
plot_prediction(results["second_pred"]["x"], results["second_pred"]["y_obs"], results["second_pred"]["y_pred"], 
                'Prediction of Second Decay from First Fit (13-20 CTG)', results["second_pred"]["filename"])
plot_prediction(results["third_pred"]["x"], results["third_pred"]["y_obs"], results["third_pred"]["y_pred"], 
                'Prediction of Third Decay from Second Fit (22-40 CTG)', results["third_pred"]["filename"])
plot_prediction(results["third_pred_best"]["x"], results["third_pred_best"]["y_obs"], results["third_pred_best"]["y_pred"], 
                'Prediction of Third Decay from Best Slope (22-40 CTG)', results["third_pred_best"]["filename"])
plot_prediction(results["combined_pred"]["x"], results["combined_pred"]["y_obs"], results["combined_pred"]["y_pred"], 
                'Prediction of Combined Second + Third Decay from First Fit (13-40 CTG)', results["combined_pred"]["filename"])

# Plot optimization result
# Construct observed log10 frequencies for 12-40 CTG
x_range = np.arange(12, 41)  # 12 to 40 (29 points)
# Extend second_fit to include 12-20 and third_fit for 22-40
x_second = np.array(results["second_fit"]["x"], dtype=float)
y_second_log = np.array(results["second_fit"]["y"], dtype=float)
x_third = np.array(results["third_fit"]["x"], dtype=float)
y_third_log = np.array(results["third_fit"]["y"], dtype=float)

# Interpolate or pad to match 12-40
from scipy.interpolate import interp1d
# Interpolate second_fit to cover 12-20
interp_second = interp1d(x_second, y_second_log, kind='linear', fill_value='extrapolate')
observed_log_12_20 = interp_second(np.arange(12, 21))  # 12 to 20 (9 points)
# Use third_fit directly for 22-40
observed_log_22_40 = y_third_log  # 22 to 40 (19 points)
# Combine, ensuring no gap at 21 (interpolate 21)
observed_log = np.concatenate([observed_log_12_20[:-1],  # 12 to 20 (8 points, exclude 20 to avoid overlap)
                              np.interp(21, x_third, y_third_log),  # Interpolate 21
                              observed_log_22_40])  # 22 to 40

plot_optimization(x_range, observed_log, results["optimization"]["expected_freq"], 
                  'Observed vs Expected Frequencies (12-40 CTG) with Best Slope', results["optimization"]["filename"])