import pandas as pd
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv("gnomAD_STR_genotypes__2025_03_17.tsv.gz", sep="\t")
print(df)
# Total rows
print("Total rows in file:", len(df))


# Filter for the DMPK locus
df_dmpk = df[df["LocusId"] == "DMPK"]
print("Rows with LocusId == 'DMPK':", len(df_dmpk))

# Save filtered file
# df_dmpk.to_csv("gnomad_DMPK_STR.tsv", sep="\t", index=False)

# Convert Allele1 and Allele2 to numeric, forcing errors to NaN
allele1 = pd.to_numeric(df_dmpk["Allele1"], errors='coerce')
allele2 = pd.to_numeric(df_dmpk["Allele2"], errors='coerce')

# Combine allele values and drop NaNs
alleles = pd.concat([allele1, allele2]).dropna()

if len(alleles) > 0:
    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(alleles, bins=range(int(alleles.min()), int(alleles.max()) + 2), edgecolor='black', color='skyblue')
    plt.title("Distribution of DMPK Allele Sizes")
    plt.xlabel("Repeat Size")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
else:
    print("No valid numeric allele data found to plot.")
