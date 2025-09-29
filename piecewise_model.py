import pandas as pd
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv("venv/gnomAD_STR_genotypes__2025_03_17.tsv.gz", sep="\t")

# Filter for the DMPK locus
df_dmpk = df[df["LocusId"] == "DMPK"]

# Convert Allele1 and Allele2 to numeric, forcing errors to NaN
allele1 = pd.to_numeric(df_dmpk["Allele1"], errors='coerce')
allele2 = pd.to_numeric(df_dmpk["Allele2"], errors='coerce')

# Combine allele values and drop NaNs
alleles = pd.concat([allele1, allele2]).dropna()

# Compute histogram for modeling
hist, bin_edges = np.histogram(alleles, bins=range(0, 121, 1))
total_alleles = np.sum(hist)
frequencies = hist / total_alleles
repeats = np.arange(0, 120)

# Model exponential decay for the first peak's decay segment (6-11 CTG, after peak at 5)
mask_first_decay = (repeats >= 6) & (repeats <= 11) & (frequencies > 0)
x_first = repeats[mask_first_decay]
y_first = np.log10(frequencies[mask_first_decay] + 1e-10)
result_first = linregress(x_first, y_first)
print("First Decay Fit (after peak at 5):")
print(f"Slope: {result_first.slope}")
print(f"Intercept: {result_first.intercept}")
print(f"R-squared: {result_first.rvalue**2}")
print(f"P-value: {result_first.pvalue}")
# Plot first fit separately
plt.figure(figsize=(8, 6))
plt.scatter(x_first, y_first, color='red', label='Observed log10(Frequency)')
plt.plot(x_first, result_first.intercept + result_first.slope * x_first, 'b-', label='Exponential Decay Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('log10(Allele Frequency)')
plt.title('First Decay Fit (after peak at 5, 6-11 CTG)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("first-decay-fit.png")


# Piecewise model for 12-40 CTG with peak at 21
mask_pre_peak = (repeats >= 12) & (repeats <= 20) & (frequencies > 0)
x_pre = repeats[mask_pre_peak]
y_pre = np.log10(frequencies[mask_pre_peak] + 1e-10)
result_pre = linregress(x_pre, y_pre)
print("Pre-Peak Decay Fit (17-20 CTG):")
print(f"Slope: {result_pre.slope}")
print(f"Intercept: {result_pre.intercept}")
print(f"R-squared: {result_pre.rvalue**2}")
print(f"P-value: {result_pre.pvalue}")

mask_post_peak = (repeats >= 22) & (repeats <= 40) & (frequencies > 0)
x_post = repeats[mask_post_peak]
y_post = np.log10(frequencies[mask_post_peak] + 1e-10)
result_post = linregress(x_post, y_post)
print("Post-Peak Decay Fit (22-40 CTG):")
print(f"Slope: {result_post.slope}")
print(f"Intercept: {result_post.intercept}")
print(f"R-squared: {result_post.rvalue**2}")
print(f"P-value: {result_post.pvalue}")

# Plot piecewise fits
plt.figure(figsize=(10, 6))
plt.scatter(x_pre, y_pre, color='green', label='Observed Pre-Peak (12-20 CTG)')
plt.plot(x_pre, result_pre.intercept + result_pre.slope * x_pre, 'g-', label='Pre-Peak Fit')
plt.scatter(x_post, y_post, color='purple', label='Observed Post-Peak (22-40 CTG)')
plt.plot(x_post, result_post.intercept + result_post.slope * x_post, 'p-', label='Post-Peak Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('log10(Allele Frequency)')
plt.title('Piecewise Decay Fits (12-20 and 22-40 CTG)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("piecewise-decay-fits-12-40.png")





# Predict pre-peak (17-20 CTG) from first fit
y_pre_pred_from_first = result_first.intercept + result_first.slope * x_pre
# Predict post-peak (22-40 CTG) from first fit
y_post_pred_from_first = result_first.intercept + result_first.slope * x_post

# Calculate prediction metrics for pre-peak from first fit
mse_pre_from_first = np.mean((y_pre - y_pre_pred_from_first) ** 2)
mae_pre_from_first = np.mean(np.abs(y_pre - y_pre_pred_from_first))
ss_res_pre = np.sum((y_pre - y_pre_pred_from_first) ** 2)
ss_tot_pre = np.sum((y_pre - np.mean(y_pre)) ** 2)
r2_pre_from_first = 1 - (ss_res_pre / ss_tot_pre) if ss_tot_pre != 0 else 0

# Calculate prediction metrics for post-peak from first fit
mse_post_from_first = np.mean((y_post - y_post_pred_from_first) ** 2)
mae_post_from_first = np.mean(np.abs(y_post - y_post_pred_from_first))
ss_res_post = np.sum((y_post - y_post_pred_from_first) ** 2)
ss_tot_post = np.sum((y_post - np.mean(y_post)) ** 2)
r2_post_from_first = 1 - (ss_res_post / ss_tot_post) if ss_tot_post != 0 else 0

print("Metrics for Pre-Peak (12-20 CTG) Predicted from First Fit:")
print(f"MSE: {mse_pre_from_first}")
print(f"MAE: {mae_pre_from_first}")
print(f"R-squared: {r2_pre_from_first}")
print("Metrics for Post-Peak (22-40 CTG) Predicted from First Fit:")
print(f"MSE: {mse_post_from_first}")
print(f"MAE: {mae_post_from_first}")
print(f"R-squared: {r2_post_from_first}")

# Plot predictions for piecewise from first fit
plt.figure(figsize=(10, 6))
plt.scatter(x_pre, y_pre, color='green', label='Observed Pre-Peak (12-20 CTG)')
plt.plot(x_pre, y_pre_pred_from_first, 'g--', label='Predicted from First Fit')
plt.scatter(x_post, y_post, color='purple', label='Observed Post-Peak (22-40 CTG)')
plt.plot(x_post, y_post_pred_from_first, 'p--', label='Predicted from First Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('log10(Allele Frequency)')
plt.title('Prediction of Piecewise Decays from First Fit (12-20 and 22-40 CTG)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("prediction-piecewise-from-first-12-40.png")



