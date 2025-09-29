import pandas as pd
import numpy as np
from scipy.stats import linregress
from scipy.signal import find_peaks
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

# Identify exact peak points
peaks, _ = find_peaks(hist, prominence=100)  # Adjust prominence for sensitivity to small peaks
peak_coords = list(zip(repeats[peaks], hist[peaks]))
print("Exact Peak Coordinates (repeat length, frequency):", peak_coords)

# Plot the full histogram with peaks highlighted
plt.figure(figsize=(10, 6))
plt.bar(repeats, hist, width=1, edgecolor='black', color='skyblue')
plt.scatter(repeats[peaks], hist[peaks], color='red', label='Peaks', zorder=5)
plt.title("Full Distribution of DMPK Allele Sizes with Peaks")
plt.xlabel("CTG Repeat Length")
plt.ylabel("Frequency")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("peaks.png")
