import tsinfer
import tskit
import cyvcf2
import numpy as np

# Load VCF
vcf = cyvcf2.VCF("dmpk_10samples_filtered.vcf")
samples = vcf.samples  # 10 samples
n_haploids = len(samples) * 2

# Sequence length (e.g., 200,001 for ±100kb)
seq_length = 46373516 - 46173454 + 1

# Initialize SampleData
with tsinfer.SampleData(sequence_length=seq_length, num_individuals=len(samples)) as sample_data:
    for variant in vcf:
        pos = variant.POS - 46173454  # Normalize to 0-based
        alleles = [variant.REF] + variant.ALT
        ancestral = variant.REF
        genotypes = variant.genotypes(samples)[:, :2].flatten()  # Diploid to haploid
        if len(set(genotypes)) > 1:  # Polymorphic sites only
            sample_data.add_site(position=pos, genotypes=genotypes, alleles=alleles, ancestral_state=ancestral)

# Infer tree sequence
ts = tsinfer.infer(sample_data)

# Simplify
ts = ts.simplify()

# Visualize
with open("dmpk_tree.svg", "w") as f:
    f.write(ts.draw_svg(size=(800, 400), y_axis=True))

print(f"Tree sequence: {ts.num_samples} samples, {ts.num_trees} trees, {ts.num_mutations} mutations.")