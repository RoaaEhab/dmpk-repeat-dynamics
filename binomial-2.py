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

# Define piecewise binomial model with same n and p, shifted and scaled
def piecewise_binom_sum_scaled(r, n, p, s1, s2, shift1=10, shift2=19):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        # First curve (shifted by shift1, 9-40)
        r_shifted1 = ri - shift1
        result[i] = s1 * binom.pmf(r_shifted1, n, p) if 0 <= r_shifted1 <= n else 0
        # Second curve (shifted by shift2, 21-40)
        if ri >= shift2:
            r_shifted2 = ri - shift2
            result[i] += s2 * binom.pmf(r_shifted2, n, p) if 0 <= r_shifted2 <= n else 0
    return result

# Define error function for optimization of s1 and s2 for fixed n and p
def error_scaled(params, n, p, shift1, shift2, x_region, y_region):
    s1, s2 = params  # Unpack s1 and s2
    fitted = piecewise_binom_sum_scaled(x_region, n, p, s1, s2, shift1, shift2)
    return np.mean((y_region - fitted) ** 2)

# Grid search over n and p, optimizing s1 and s2 for each combination
n_range = np.arange(20, 51, 5)  
p_range = np.arange(0.1, 0.51, 0.1)  
shift1_range = np.arange(7, 11, 1)  
shift2_range = np.arange(16, 20, 1) 
best_n = None
best_p = None
best_shift1 = None
best_shift2 = None
best_s1 = None
best_s2 = None
best_mse = float('inf')

print("Grid search for n and p with optimized s1 and s2:")
mask_region = (repeats >= 9) & (repeats <= 40)
x_region = repeats[mask_region]
y_region = frequencies[mask_region]

for n in n_range:
    for p in p_range:
        for shift1 in shift1_range:
            for shift2 in shift2_range:
                initial_guess = [1.0, 1.0]  
                bounds = [(0.01, 50.0), (0.01, 50.0)]  
                result = minimize(lambda params: error_scaled(params, n, p, shift1, shift2, x_region, y_region), 
                                 initial_guess, bounds=bounds, method='L-BFGS-B')
                s1, s2 = result.x
                mse = result.fun
                
                # print(f"n = {n}, p = {p:.1f}, shift1 = {shift1}, shift2 = {shift2}, s1 = {s1}, s2 = {s2}, MSE = {mse}")
                if mse < best_mse:
                    best_mse = mse
                    best_n = n
                    best_p = p
                    best_shift1 = shift1
                    best_shift2 = shift2
                    best_s1 = s1
                    best_s2 = s2

print(f"\nBest fit: n = {best_n}, p = {best_p:.3f}, shift1 = {best_shift1}, shift2 = {best_shift2}, "
      f"s1 = {best_s1}, s2 = {best_s2}, MSE = {best_mse}")

# Apply best model to 9-40 CTG
fitted = piecewise_binom_sum_scaled(x_region, best_n, best_p, best_s1, best_s2, best_shift1, best_shift2)

# Compute R-squared
ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted) ** 2)
r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"Final fit: n = {best_n}, p = {best_p:.3f}, shift1 = {best_shift1}, shift2 = {best_shift2}, "
      f"s1 = {best_s1}, s2 = {best_s2}, MSE = {best_mse}, R-squared = {r2}")
print(f"Piecewise equation: f(r) = {best_s1} * binom(r - {best_shift1}, {best_n}, {best_p:.3f}) for r < {best_shift2}, "
      f"{best_s1} * binom(r - {best_shift1}, {best_n}, {best_p:.3f}) + {best_s2} * binom(r - {best_shift2}, {best_n}, {best_p:.3f}) for r >= {best_shift2}")

# Plotting with adjusted range
# Combined plot
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted, 'r-', label='Combined Binomial Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Best Piecewise Binomial Fit for 9-40 CTG (n = {best_n}, p = {best_p:.3f}, shift1 = {best_shift1}, shift2 = {best_shift2})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"best-binomial-fit-9-40-n_{best_n}_p_{best_p:.3f}_shift1_{best_shift1}_shift2_{best_shift2}.png"))
plt.close()

# Individual plots with valid range
# Plot for first curve (shifted by best_shift1, limited to valid range)
x_mu1 = x_region[(x_region - best_shift1 >= 0) & (x_region - best_shift1 <= best_n)]
fitted_mu1 = best_s1 * np.array([binom.pmf(r - best_shift1, best_n, best_p) for r in x_mu1])
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_mu1, fitted_mu1, 'b-', label=f's1 = {best_s1}, shift = {best_shift1}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'First Binomial Fit (n = {best_n}, p = {best_p:.3f}, shift by {best_shift1})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-binomial-fit-mu1_n_{best_n}_p_{best_p:.3f}_shift_{best_shift1}.png"))
plt.close()

# Plot for second curve (21-40 CTG, shifted by best_shift2)
mask_mu2 = (repeats >= best_shift2) & (repeats <= 40)
x_mu2 = repeats[mask_mu2]
y_mu2 = frequencies[mask_mu2]
x_mu2_valid = x_mu2[(x_mu2 - best_shift2 >= 0) & (x_mu2 - best_shift2 <= best_n)]
fitted_mu2 = best_s2 * np.array([binom.pmf(r - best_shift2, best_n, best_p) for r in x_mu2_valid])

plt.figure(figsize=(10, 6))
plt.bar(x_mu2, y_mu2, width=1, label='Observed (21-40)', alpha=0.7)
plt.plot(x_mu2_valid, fitted_mu2, 'g-', label=f's2 = {best_s2}, shift = {best_shift2}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Second Binomial Fit (n = {best_n}, p = {best_p:.3f}, shift by {best_shift2})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-binomial-fit-mu2_n_{best_n}_p_{best_p:.3f}_shift_{best_shift2}.png"))
plt.close()