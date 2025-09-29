# import pandas as pd
# import numpy as np
# from scipy.optimize import minimize_scalar
# import matplotlib.pyplot as plt
# import os

# # Create 'figures' folder if it doesn't exist
# figures_dir = "figures"
# if not os.path.exists(figures_dir):
#     os.makedirs(figures_dir)

# # Load and prepare data
# df = pd.read_csv("venv/gnomAD_STR_genotypes__2025_03_17.tsv.gz", sep="\t")
# df_dmpk = df[df["LocusId"] == "DMPK"]
# allele1 = pd.to_numeric(df_dmpk["Allele1"], errors='coerce')
# allele2 = pd.to_numeric(df_dmpk["Allele2"], errors='coerce')
# alleles = pd.concat([allele1, allele2]).dropna()
# hist, bin_edges = np.histogram(alleles, bins=range(0, 121, 1))
# frequencies = hist / np.sum(hist)
# repeats = np.arange(0, 120)

# # Define functions for exponential decay (single slope)
# def ModelExpectation(slope, peak1=12, x=np.arange(12, 41)):
#     f_peak1_log = np.log10(frequencies[peak1] + 1e-10)
#     y_expected_log = f_peak1_log + slope * (x - peak1)
#     expected_freq = 10 ** y_expected_log
#     return expected_freq

# def Error(slope):
#     x = np.arange(12, 41)
#     expected_freq = ModelExpectation(slope, x=x)
#     observed_freq_log = np.log10(frequencies[12:41] + 1e-10)
#     expected_freq_log = np.log10(expected_freq + 1e-10)
#     mse = np.mean((observed_freq_log - expected_freq_log) ** 2)
#     return mse

# # Optimize to find the best slope for 12-40
# result_opt = minimize_scalar(Error, bounds=(-0.15, -0.1), method='bounded')
# best_slope = result_opt.x
# min_error = result_opt.fun
# print(f"Best slope from optimization (log10 decay rate) for 12-40: {best_slope}")
# print(f"Minimum MSE for 12-40: {min_error}")

# # Expected frequencies with best slope for 12-40
# expected_freq_12_40 = ModelExpectation(best_slope, x=np.arange(12, 41))

# # Generic function to compute residuals for 21-40
# def compute_residuals(x, observed, slope, peak1=12, start_point=21):
#     # Compute expected frequencies based on the input slope
#     expected = ModelExpectation(slope, peak1=peak1, x=x)
    
#     # Ensure x, observed, and expected are aligned
#     mask = x >= start_point
#     x_range = x[mask]
#     observed_range = observed[mask]
#     expected_range = expected[mask]
#     residuals = observed_range - expected_range
#     return residuals

# # Prepare data for 12-40
# x_12_40 = np.arange(12, 41)  # 12 to 40 CTG (29 points)
# observed_freq_12_40 = 10 ** np.log10(frequencies[12:41] + 1e-10)
# x_21_40 = np.arange(21, 41)  # 21 to 40 CTG (20 points)
# observed_freq_21_40 = 10 ** np.log10(frequencies[21:41] + 1e-10)

# # Compute residuals for 21-40 using the generic function with the best slope
# residuals_21_40 = compute_residuals(x_12_40, observed_freq_12_40, best_slope, start_point=21)
# print(f"Residuals for 21-40 CTG: {residuals_21_40}")

# # Combine model: expected + residuals for 21-40 (for visualization, no fitting)
# expected_freq_21_40 = ModelExpectation(best_slope, x=x_21_40)  # Expected for 21-40
# combined_freq_21_40 = expected_freq_21_40 + residuals_21_40  # This should match observed

# # Compute R-squared for the combined model (21-40) to check consistency
# ss_tot_21_40 = np.sum((observed_freq_21_40 - np.mean(observed_freq_21_40)) ** 2)
# ss_res_21_40 = np.sum((observed_freq_21_40 - combined_freq_21_40) ** 2)
# r2_21_40 = 1 - (ss_res_21_40 / ss_tot_21_40) if ss_tot_21_40 != 0 else 0
# print(f"R-squared for 21-40 combined model: {r2_21_40}")

# # Plotting
# # Observed vs Expected for 12-40
# plt.figure(figsize=(10, 6))
# plt.bar(np.arange(12, 41), observed_freq_12_40, width=1, label='Observed', alpha=0.7)
# plt.plot(np.arange(12, 41), expected_freq_12_40, 'r-', label='Expected from 12-40')
# plt.plot(np.arange(21, 41), combined_freq_21_40, 'g--', label='Combined (21-40)')
# plt.xlabel('CTG Repeat Length')
# plt.ylabel('Frequency')
# plt.title('Observed vs Expected Frequencies (12-40 CTG)')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(os.path.join(figures_dir, "observed-vs-expected-12-40-test.png"))
# plt.close()

# # Plot residuals for 21-40
# plt.figure(figsize=(8, 6))
# plt.bar(x_21_40, residuals_21_40, width=1, label='Residuals', alpha=0.7)
# plt.xlabel('CTG Repeat Length')
# plt.ylabel('Residual Frequency')
# plt.title('Residuals (21-40 CTG)')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(os.path.join(figures_dir, "residuals-21-40-test.png"))
# plt.close()

# # Print the equation
# f_12 = frequencies[12]
# print(f"Equation for expected decay (12-40 CTG): f(r) = {f_12} * 10^({best_slope} * (r - 12))")
# print("Residuals are slope-dependent: residuals(r, s) = observed(r) - expected(r, s)")
# print("Combined equation for 21-40 CTG: f(r, s) = expected(r, s) + residuals(r, s)")
import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import os

# Create 'figures' folder if it doesn't exist
figures_dir = "exponential-figures"
if not os.path.exists(figures_dir):
    os.makedirs(figures_dir)

# Load and prepare data
df = pd.read_csv("venv/gnomAD_STR_genotypes__2025_03_17.tsv.gz", sep="\t")
df_dmpk = df[df["LocusId"] == "DMPK"]
allele1 = pd.to_numeric(df_dmpk["Allele1"], errors='coerce')
allele2 = pd.to_numeric(df_dmpk["Allele2"], errors='coerce')
alleles = pd.concat([allele1, allele2]).dropna()
hist, bin_edges = np.histogram(alleles, bins=range(0, 121, 1))
frequencies = hist / np.sum(hist)
repeats = np.arange(0, 120)

# Define functions for exponential decay (single slope)
def ModelExpectation(slope, peak1=12, peak2 =21, x=np.arange(12, 41, dtype=float)):
    
    f_peak1_log = np.log10(frequencies[peak1] + 1e-10)
    f_peak2_log = np.log10(frequencies[peak2] + 1e-10)
    y_peak1_expected_log = f_peak1_log + slope * (x - peak1)
    expected_freq_peak1 = 10 ** y_peak1_expected_log
    
    expected_freq_peak2 = np.array([0]* len(expected_freq_peak1), dtype=float) #use zero like 
    y_peak2_expected_log = np.array([1]* len(expected_freq_peak1), dtype=float)
    for i, xi in enumerate(x):
        if xi >= peak2:
            y_peak2_expected_log[i] = f_peak2_log + slope * (xi - peak2)
            expected_freq_peak2[i] = 10 ** y_peak2_expected_log[i]
        
        
        expected_freq =expected_freq_peak1 + expected_freq_peak2
    return expected_freq

def Error(slope):
    x = np.arange(12, 41)
    expected_freq = ModelExpectation(slope, x=x)
    observed_freq_log = np.log10(frequencies[12:41] + 1e-10)
    expected_freq_log = np.log10(expected_freq + 1e-10)
    mse = np.mean((observed_freq_log - expected_freq_log) ** 2)
    return mse

# Optimize to find the best slope for 12-40
result_opt = minimize_scalar(Error, bounds=(-0.15, -0.1), method='bounded')
best_slope = result_opt.x
min_error = result_opt.fun
print(f"Best slope from optimization (log10 decay rate) for 12-40: {best_slope}")
print(f"Minimum MSE for 12-40 (optimization): {min_error}")

# Expected frequencies with best slope for 12-40
expected_freq_12_40 = ModelExpectation(best_slope, x=np.arange(12, 41))

# Compute error metrics for the full 12-40 range
observed_freq_12_40 = 10 ** np.log10(frequencies[12:41] + 1e-10)
ss_tot_12_40 = np.sum((observed_freq_12_40 - np.mean(observed_freq_12_40)) ** 2)
ss_res_12_40 = np.sum((observed_freq_12_40 - expected_freq_12_40) ** 2)
r2_12_40 = 1 - (ss_res_12_40 / ss_tot_12_40) if ss_tot_12_40 != 0 else 0
mse_12_40 = np.mean((observed_freq_12_40 - expected_freq_12_40) ** 2)
print(f"MSE for two-peak model (12-40): {mse_12_40}")
print(f"R-squared for two-peak model (12-40): {r2_12_40}")

# # Compute residuals only for 21-40 using the best slope
# def compute_residuals(x, observed, slope, peak1=12, start_point=21):
#     expected = ModelExpectation(slope, peak1=peak1, x=x)
#     mask = x >= start_point
#     x_range = x[mask]
#     observed_range = observed[mask]
#     expected_range = expected[mask]
#     residuals = observed_range - expected_range
#     return residuals, x_range

# observed_freq_12_40 = 10 ** np.log10(frequencies[12:41] + 1e-10)
# residuals_21_40, x_21_40 = compute_residuals(np.arange(12, 41), observed_freq_12_40, best_slope, start_point=21)

# # Combined model: expected for 12-20, expected + residuals for 21-40
# combined_freq_12_40 = expected_freq_12_40.copy()
# combined_freq_12_40[x_21_40 - 12] = expected_freq_12_40[x_21_40 - 12] + residuals_21_40  # Adjust index offset

# # Compute error metrics for the full 12-40 range
# ss_tot_12_40 = np.sum((observed_freq_12_40 - np.mean(observed_freq_12_40)) ** 2)
# ss_res_12_40 = np.sum((observed_freq_12_40 - combined_freq_12_40) ** 2)
# r2_12_40 = 1 - (ss_res_12_40 / ss_tot_12_40) if ss_tot_12_40 != 0 else 0
# mse_12_40 = np.mean((observed_freq_12_40 - combined_freq_12_40) ** 2)
# print(f"MSE for combined model (12-40): {mse_12_40}")
# print(f"R-squared for combined model (12-40): {r2_12_40}")

# Plotting
plt.figure(figsize=(10, 6))
plt.bar(np.arange(12, 41), observed_freq_12_40, width=1, label='Observed', alpha=0.7)
plt.plot(np.arange(12, 41), expected_freq_12_40, 'r-', label='Two-Peak Fit (12-40)')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title('Observed vs Two-Peak Fit Frequencies (12-40 CTG)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "observed-vs-two-peak-12-40.png"))
plt.close()

# Print the equation
f_12 = frequencies[12]
f_21 = frequencies[21]
print(f"Equation for two-peak decay (12-40 CTG):")
print(f"  For r < 21: f(r) = {f_12} * 10^({best_slope} * (r - 12))")
print(f"  For r >= 21: f(r) = {f_12} * 10^({best_slope} * (r - 12)) + {f_21} * 10^({best_slope} * (r - 21))")
# # Observed vs Expected for 12-40
# plt.figure(figsize=(10, 6))
# plt.bar(np.arange(12, 41), observed_freq_12_40, width=1, label='Observed', alpha=0.7)
# plt.plot(np.arange(12, 41), expected_freq_12_40, 'r-', label='Expected (12-40)')
# plt.plot(np.arange(12, 41), combined_freq_12_40, 'g--', label='Combined (12-40)')
# plt.xlabel('CTG Repeat Length')
# plt.ylabel('Frequency')
# plt.title('Observed vs Expected Frequencies (12-40 CTG)')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(os.path.join(figures_dir, "observed-vs-expected-12-40-test.png"))
# plt.close()

# # Plot residuals for 21-40
# plt.figure(figsize=(8, 6))
# plt.bar(x_21_40, residuals_21_40, width=1, label='Residuals', alpha=0.7)
# plt.xlabel('CTG Repeat Length')
# plt.ylabel('Residual Frequency')
# plt.title('Residuals (21-40 CTG)')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(os.path.join(figures_dir, "residuals-21-40-test.png"))
# plt.close()

# # Print the equation
# f_12 = frequencies[12]
# print(f"Equation for expected decay (12-40 CTG): f(r) = {f_12} * 10^({best_slope} * (r - 12))")
# print("Residuals are slope-dependent: residuals(r, s) = observed(r) - expected(r, s) for r >= 21")
# print("Combined equation for 12-40 CTG: f(r, s) = expected(r, s) for r < 21, expected(r, s) + residuals(r, s) for r >= 21")