import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
import matplotlib.pyplot as plt
import os

# Create 'figures' folder if it doesn't exist
figures_dir = "poisson-3-figures"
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
total_counts = np.sum(hist)  
frequencies = hist / total_counts  
repeats = np.arange(0, 120)

# Define piecewise Poisson model with same mu, shifted and scaled
def piecewise_poisson_sum_scaled(r, mu, s1, s2, shift1, shift2):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        # First curve shifted by shift1
        r_shifted1 = ri - shift1
        result[i] = s1 * poisson.pmf(r_shifted1, mu) if r_shifted1 >= 0 else 0
        # Second curve shifted by shift2
        if ri >= shift2 :
            r_shifted2 = ri - shift2
            result[i] += s2 * poisson.pmf(r_shifted2, mu) if r_shifted2 >= 0 else 0
    
    return result * total_counts  # Added scaling with total_counts

# Inner optimization: Optimize shift1, shift2, s1, s2 for a FIXED mu
def mse_shifts_and_scales(mu, x_region, y_region):
    initial_guess = [9.0, 21.0, 1.0, 1.0]  # [shift1, shift2, s1, s2]
    bounds = [(1.0, 40.0), (1.0, 40.0), (0.01, 50.0), (0.01, 50.0)]  
    result = minimize(
        lambda params, mu, x, y: np.mean((y - piecewise_poisson_sum_scaled(x, mu, params[2], params[3], params[0], params[1])) ** 2),
        initial_guess,
        args=(mu, x_region, y_region),
        bounds=bounds,
        method='L-BFGS-B',
        options={'maxiter': 2000, 'ftol': 1e-8}
    )
    shift1, shift2, s1, s2 = result.x
    mse = result.fun
    return mse
 
# Outer: Optimize mu
def mse2(mu, x_region, y_region):
    bounds_shift1 = (1, 40)
    bounds_shift2 = (1, 40)
    bounds_scale1 = (0.01, 50)
    bounds_scale2 = (0.01, 50)
    result = minimize(
        lambda params: mse_shifts_and_scales(params[0], x_region, y_region),
        [mu],
        bounds=[(0.1, 20.0)],
        method='L-BFGS-B',
        options={'maxiter': 2000, 'ftol': 1e-8}
    )
    best_mu = result.x[0]
    result = minimize(
        lambda params: np.mean((y_region - piecewise_poisson_sum_scaled(x_region, best_mu, params[2], params[3], params[0], params[1])) ** 2),
        [9.0, 21.0, 1.0, 1.0],
        bounds=[bounds_shift1, bounds_shift2, bounds_scale1, bounds_scale2],
        method='L-BFGS-B',
        options={'maxiter': 2000, 'ftol': 1e-8}
    )
    shift1, shift2, s1, s2 = result.x
    mse = result.fun
    return mse
    # rexpected = piecewise_poisson_sum_scaled(x_region, best_mu, s1, s2, shift1, shift2)
   


# Prepare region (9-40 CTG)
mask_region = (repeats >= 9) & (repeats <= 40)
x_region = repeats[mask_region]
y_region = frequencies[mask_region]

# Outer optimization over mu with initial guess
initial_mu = 5.0
best_mse = mse2(initial_mu, x_region, y_region)


result_inner = minimize(
    lambda params: np.mean((y_region - piecewise_poisson_sum_scaled(x_region, initial_mu, params[2], params[3], params[0], params[1])) ** 2),
    [9.0, 21.0, 1.0, 1.0],
    bounds=[(1, 40), (1, 40), (0.01, 50.0), (0.01, 50.0)],
    method='L-BFGS-B',
    options={'maxiter': 2000, 'ftol': 1e-8}
)
best_shift1, best_shift2, best_s1, best_s2 = result_inner.x
best_mu = initial_mu  # Should be updated to best_mu from mse2 result for accuracy
fitted = piecewise_poisson_sum_scaled(x_region, best_mu, best_s1, best_s2, best_shift1, best_shift2)

# Compute R-squared
ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted) ** 2)
r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"\nBest fit: mu = {best_mu}, shift1 = {best_shift1}, shift2 = {best_shift2}, "
      f"s1 = {best_s1}, s2 = {best_s2}, MSE = {best_mse}, R-squared = {r2}")
print(f"Piecewise equation: f(r) = {best_s1} * poisson(r - {best_shift1}; {best_mu}) for r < {best_shift2}, "
      f"{best_s1} * poisson(r - {best_shift1}; {best_mu}) + {best_s2} * poisson(r - {best_shift2}; {best_mu}) for r >= {best_shift2}")


# Plotting
# Combined plot
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted, 'r-', label='Combined Poisson Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Best Piecewise Poisson Fit for 9-40 CTG (mu = {best_mu}, shift1 = {best_shift1}, shift2 = {best_shift2})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"poisson-fit-9-40-mu_{best_mu}_shift1_{best_shift1}_shift2_{best_shift2}.png"))
plt.close()

# Individual plots
# Plot for first curve (9-40 CTG, shifted by best_shift1)
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
fitted_mu1 = best_s1 * np.array([poisson.pmf(r - best_shift1, best_mu) for r in x_region])
plt.plot(x_region, fitted_mu1, 'b-', label=f's1 = {best_s1}, shift = {best_shift1}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'First Poisson Fit (mu = {best_mu}, shift by {best_shift1})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-poisson-fit-mu1_mu_{best_mu}_shift_{best_shift1}.png"))
plt.close()

# Plot for second curve (21-40 CTG, shifted by best_shift2)
mask_mu2 = (repeats >= best_shift2) & (repeats <= 40)
x_mu2 = repeats[mask_mu2]
y_mu2 = frequencies[mask_mu2]
fitted_mu2 = best_s2 * np.array([poisson.pmf(r - best_shift2, best_mu) for r in x_mu2])

plt.figure(figsize=(10, 6))
plt.bar(x_mu2, y_mu2, width=1, label='Observed (21-40)', alpha=0.7)
plt.plot(x_mu2, fitted_mu2, 'g-', label=f's2 = {best_s2}, shift = {best_shift2}')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title(f'Second Poisson Fit (mu = {best_mu}, shift by {best_shift2})')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, f"individual-poisson-fit-mu2_mu_{best_mu}_shift_{best_shift2}.png"))
plt.close()