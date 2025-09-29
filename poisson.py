import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
import matplotlib.pyplot as plt
import os

# Create 'figures' folder if it doesn't exist
figures_dir = "poisson-figures"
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

# Define piecewise Poisson model without scaling
def piecewise_poisson_sum(r, mu1, mu2):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        result[i] = poisson.pmf(ri, mu1)
        if ri >= 21:
            result[i] += poisson.pmf(ri, mu2)
    return result

# Define error function for mu optimization 
def error_mu(params):
    mu1, mu2 = params
    mask_region = (repeats >= 9) & (repeats <= 40)
    x_region = repeats[mask_region]
    y_region = frequencies[mask_region]
    fitted = piecewise_poisson_sum(x_region, mu1, mu2)
    return np.mean((y_region - fitted) ** 2)

# Optimize mu1 and mu2 jointly
initial_guess_mu = [12.0, 21.0]
bounds_mu = [(9.0, 15.0), (18, 25)]
result_mu = minimize(error_mu, initial_guess_mu, bounds=bounds_mu, method='L-BFGS-B')
mu1, mu2 = result_mu.x
min_error_mu = result_mu.fun

# Apply model to 9-40 CTG for mu optimization
mask_region = (repeats >= 9) & (repeats <= 40)
x_region = repeats[mask_region]
y_region = frequencies[mask_region]
fitted = piecewise_poisson_sum(x_region, mu1, mu2)

# # Fit model to 9-40 CTG using curve_fit
# mask_region = (repeats >= 9) & (repeats <= 40)
# x_region = repeats[mask_region]
# y_region = frequencies[mask_region]
# popt, _ = curve_fit(piecewise_poisson_sum, x_region, y_region, p0=[12.0, 21.0], 
#                     bounds=([9.0, 20.0], [15.0, 23.0]))  
# mu1, mu2 = popt
# fitted = piecewise_poisson_sum(x_reg(9.0, 15.0), (20.0, 23.0)ion, mu1, mu2)
# Compute R-squared for mu optimization

ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted) ** 2)
r2_mu = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"Optimized mu1 = {mu1}, Optimized mu2 = {mu2}, Minimum MSE = {min_error_mu}")
print(f"R-squared = {r2_mu}")
# Plot the results for optimized mus
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted, 'r-', label='Piecewise Poisson Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title('Piecewise Poisson Fit for 9-40 CTG')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "piecewise-poisson-sum-9-40.png"))
plt.close()

# Define piecewise Poisson model with scaling
def piecewise_poisson_sum_scaled(r, s1, s2, mu1=12, mu2=21):
    result = np.zeros_like(r, dtype=float)
    for i, ri in enumerate(r):
        result[i] = s1 * poisson.pmf(ri, mu1)
        if ri >= 18:
            result[i] += s2 * poisson.pmf(ri, mu2)
    return result

# Define error function for scaling optimization
def error_scaled(params):
    s1, s2 = params
    mask_region = (repeats >= 9) & (repeats <= 40)
    x_region = repeats[mask_region]
    y_region = frequencies[mask_region]
    fitted = piecewise_poisson_sum_scaled(x_region, s1, s2)
    return np.mean((y_region - fitted) ** 2)

# Optimize s1 and s2 jointly
initial_guess_scaled = [1.0, 1.0]
bounds_scaled = [(0.1, 10.0), (0.01, 10.0)]
result_scaled = minimize(error_scaled, initial_guess_scaled, bounds=bounds_scaled, method='L-BFGS-B')
s1, s2 = result_scaled.x
min_error_scaled = result_scaled.fun

# Apply scaled model to 9-40 CTG
fitted_scaled = piecewise_poisson_sum_scaled(x_region, s1, s2)

# Compute R-squared for scaled optimization
ss_tot = np.sum((y_region - np.mean(y_region)) ** 2)
ss_res = np.sum((y_region - fitted_scaled) ** 2)
r2_scaled = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

print(f"Optimized s1 = {s1}, Optimized s2 = {s2}, Minimum MSE = {min_error_scaled}")
print(f"R-squared = {r2_scaled}")

# Plot the results for scaled
plt.figure(figsize=(10, 6))
plt.bar(x_region, y_region, width=1, label='Observed', alpha=0.7)
plt.plot(x_region, fitted_scaled, 'r-', label='Piecewise Poisson Scaled Fit')
plt.xlabel('CTG Repeat Length')
plt.ylabel('Frequency')
plt.title('Piecewise Poisson Fit with Scaling for 9-40 CTG')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "piecewise-poisson-scaled-9-40.png"))
plt.close()

