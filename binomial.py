import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom
import matplotlib.pyplot as plt
import os

# Create 'figures' folder if it doesn't exist
figures_dir = "binomial-figures"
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

# Define piecewise binomial model with scaling, starting at 21 CTG
def piecewise_binomial_sum(r, p1, p2,  n1=12, n2=21):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        result[i] =  binom.pmf(ri, n1, p1)
        if ri >= 21:
            result[i] += binom.pmf(ri, n2, p2)
    return result

# Define error function for joint optimization 
def error_joint(params):
    p1, p2= params
    mask_region = (repeats >= 9) & (repeats <= 40)
    x_region = repeats[mask_region]
    y_region = frequencies[mask_region]
    fitted = piecewise_binomial_sum(x_region, p1, p2)
    return np.mean((y_region - fitted) ** 2)

# Optimize p1, p2, s1, and s2 jointly
initial_guess_joint = [0.5, 0.5]  
bounds_joint = [(0.1, 0.9), (0.1, 0.9)]  
result_joint = minimize(error_joint, initial_guess_joint, bounds=bounds_joint, method='L-BFGS-B')
p1, p2= result_joint.x
min_error_joint = result_joint.fun

# Apply model to 9-40 CTG
mask_region = (repeats >= 9) & (repeats <= 40)
x_region = repeats[mask_region]
y_region = frequencies[mask_region]
fitted = piecewise_binomial_sum(x_region, p1, p2)

# Compute R-squared
ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted) ** 2)
r2_joint = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"Optimized p1 = {p1}, Optimized p2 = {p2} "
      f"Minimum MSE (raw) = {min_error_joint}")
print(f"R-squared = {r2_joint}")


# Plot the results
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted, 'r-', label='Piecewise Binomial Joint Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title('Piecewise Binomial Fit with Joint Optimization for 9-40 CTG')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "piecewise-binomial-joint-9-40.png"))
plt.close()