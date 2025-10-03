import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
import matplotlib.pyplot as plt
import os

# Create 'figures' folder if it doesn't exist
figures_dir = "poisson-2-figures"
if not os.path.exists(figures_dir):
    os.makedirs(figures_dir)

# Load and prepare data
df = pd.read_csv("venv/gnomAD_STR_genotypes__2025_03_17.tsv.gz", sep="\t")
df_dmpk = df[df["LocusId"] == "DMPK"]
allele1 = pd.to_numeric(df_dmpk["Allele1"], errors='coerce')
allele2 = pd.to_numeric(df_dmpk["Allele2"], errors='coerce')
alleles = pd.concat([allele1, allele2]).dropna()
hist, bin_edges = np.histogram(alleles, bins=range(0, 121, 1))
total_counts = np.sum(hist)  
frequencies = hist / total_counts  
repeats = np.arange(0, 120)

# Prepare region (9-40 CTG)
mask_region = (repeats >= 9) & (repeats <= 40)
x_region = repeats[mask_region]
y_region = frequencies[mask_region]

# Define piecewise Poisson model with same mu, shifted and scaled
def piecewise_poisson_sum_scaled(r, mu, s1, s2, shift1, shift2):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        # First curve shifted by shift1
        r_shifted1 = ri - shift1
        result[i] = s1 * poisson.pmf(r_shifted1, mu) if r_shifted1 >= 0 else 0
        # Second curve shifted by shift2
        if ri >= shift2:
            r_shifted2 = ri - shift2
            result[i] += s2 * poisson.pmf(r_shifted2, mu) if r_shifted2 >= 0 else 0
    return result * total_counts  

# Define error function for optimization of s1 and s2
def error_scaled(params, mu, shift1, shift2, x_region, y_region):
    s1, s2 = params  # Unpack s1 and s2
    fitted = piecewise_poisson_sum_scaled(x_region, mu, s1, s2, shift1, shift2)
    return np.mean((y_region - fitted / total_counts) ** 2)  

# Grid search: optimizing s1 and s2 for each combination
mu_range = np.arange(0.0, 6.0, 0.1)  
shift1_range = np.arange(7.0, 13.0, 0.5)  
shift2_range = np.arange(16.0, 22.0, 0.5)  
best_mu = None
best_shift1 = None
best_shift2 = None
best_s1 = None
best_s2 = None
best_mse = float('inf')

print("Grid search for low mu and shifts with optimized s1 and s2:")
for mu in mu_range:
    for shift1 in shift1_range:
        for shift2 in shift2_range:
            if shift2 <= shift1:  # Enforce shift2 > shift1
                continue
            # Initial guess for scales
            initial_guess = [1.0, 0.1]  
            bounds = [(0.01, 5.0), (0.01, 5.0)] 
            result = minimize(lambda params: error_scaled(params, mu, shift1, shift2, x_region, y_region),
                             initial_guess, bounds=bounds, method='L-BFGS-B')
            s1, s2 = result.x
            mse = result.fun
            if mse < best_mse:
                best_mse = mse
                best_mu = mu
                best_shift1 = shift1
                best_shift2 = shift2
                best_s1 = s1
                best_s2 = s2

print(f"\nBest fit: mu = {best_mu:.2f}, shift1 = {best_shift1:.2f}, shift2 = {best_shift2:.2f}, "
      f"s1 = {best_s1:.2f}, s2 = {best_s2:.2f}, MSE = {best_mse:.6f}")

# Apply best model to 9-40 CTG
fitted = piecewise_poisson_sum_scaled(x_region, best_mu, best_s1, best_s2, best_shift1, best_shift2)

# Compute R-squared
ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted / total_counts) ** 2)
r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"Final fit: mu = {best_mu:.2f}, shift1 = {best_shift1:.2f}, shift2 = {best_shift2:.2f}, "
      f"s1 = {best_s1:.2f}, s2 = {best_s2:.2f}, MSE = {best_mse:.6f}, R-squared = {r2:.4f}")
print(f"Piecewise equation: f(r) = {best_s1:.2f} * poisson(r - {best_shift1:.2f}; {best_mu:.2f}) for r < {best_shift2:.2f}, "
      f"{best_s1:.2f} * poisson(r - {best_shift1:.2f}; {best_mu:.2f}) + {best_s2:.2f} * poisson(r - {best_shift2:.2f}; {best_mu:.2f}) for r >= {best_shift2:.2f}")

# Plotting
# Combined plot
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted / total_counts, 'r-', label='Combined Poisson Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Best Piecewise Poisson Fit for 9-40 CTG (mu = {best_mu:.2f}, shift1 = {best_shift1:.2f}, shift2 = {best_shift2:.2f})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"poisson-fit-9-40-mu_{best_mu:.2f}_shift1_{best_shift1:.2f}_shift2_{best_shift2:.2f}.png"))
plt.close()

# Individual plots
# Plot for first curve (9-40 CTG, shifted by best_shift1)
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
x_mu1 = x_region[(x_region - best_shift1 >= 0)]
fitted_mu1 = best_s1 * np.array([poisson.pmf(r - best_shift1, best_mu) for r in x_mu1]) * total_counts
plt.plot(x_mu1, fitted_mu1 / total_counts, 'b-', label=f's1 = {best_s1:.2f}, shift = {best_shift1:.2f}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'First Poisson Fit (mu = {best_mu:.2f}, shift by {best_shift1:.2f})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-poisson-fit-mu1_mu_{best_mu:.2f}_shift_{best_shift1:.2f}.png"))
plt.close()

# Plot for second curve (21-40 CTG, shifted by best_shift2)
mask_mu2 = (repeats >= best_shift2) & (repeats <= 40)
x_mu2 = repeats[mask_mu2]
y_mu2 = frequencies[mask_mu2]
x_mu2_valid = x_mu2[(x_mu2 - best_shift2 >= 0)]
fitted_mu2 = best_s2 * np.array([poisson.pmf(r - best_shift2, best_mu) for r in x_mu2_valid]) * total_counts

plt.figure(figsize=(10, 6))
plt.bar(x_mu2, y_mu2, width=1, label='Observed (21-40)', alpha=0.7)
plt.plot(x_mu2_valid, fitted_mu2 / total_counts, 'g-', label=f's2 = {best_s2:.2f}, shift = {best_shift2:.2f}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Second Poisson Fit (mu = {best_mu:.2f}, shift by {best_shift2:.2f})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-poisson-fit-mu2_mu_{best_mu:.2f}_shift_{best_shift2:.2f}.png"))
plt.close()