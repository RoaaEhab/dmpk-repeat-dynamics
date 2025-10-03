import pandas as pd
import numpy as np
from scipy.stats import linregress
import json
from scipy.optimize import minimize_scalar
import exponential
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

# Second decay (after peak at 12, e.g., 13-20 CTG)
mask_second_decay = (repeats >= 13) & (repeats <= 20) & (frequencies > 0)
x_second = repeats[mask_second_decay]
y_second = np.log10(frequencies[mask_second_decay] + 1e-10)
result_second = linregress(x_second, y_second)
print("Second Decay Fit (after peak at 12):")
print(f"Slope: {result_second.slope}")
print(f"Intercept: {result_second.intercept}")
print(f"R-squared: {result_second.rvalue**2}")
print(f"P-value: {result_second.pvalue}")

# Third decay (after peak at 21, e.g., 22-40 CTG)
mask_third_decay = (repeats >= 22) & (repeats <= 40) & (frequencies > 0)
x_third = repeats[mask_third_decay]
y_third = np.log10(frequencies[mask_third_decay] + 1e-10)
result_third = linregress(x_third, y_third)
print("Third Decay Fit (after peak at 21):")
print(f"Slope: {result_third.slope}")
print(f"Intercept: {result_third.intercept}")
print(f"R-squared: {result_third.rvalue**2}")
print(f"P-value: {result_third.pvalue}")

# Predict second decay from first fit
y_second_pred_from_first = result_first.intercept + result_first.slope * x_second
# Calculate prediction metrics for second decay from first fit
mse_second_from_first = np.mean((y_second - y_second_pred_from_first) ** 2)
mae_second_from_first = np.mean(np.abs(y_second - y_second_pred_from_first))
ss_res_second = np.sum((y_second - y_second_pred_from_first) ** 2)
ss_tot_second = np.sum((y_second - np.mean(y_second)) ** 2)
r2_second_from_first = 1 - (ss_res_second / ss_tot_second) if ss_tot_second != 0 else 0
print("Metrics for Second Decay Predicted from First Fit:")
print(f"MSE: {mse_second_from_first}")
print(f"MAE: {mae_second_from_first}")
print(f"R-squared: {r2_second_from_first}")

# Predict third decay from second fit
y_third_pred_from_second = result_second.intercept + result_second.slope * x_third
# Calculate prediction metrics for third decay from second fit
mse_third_from_second = np.mean((y_third - y_third_pred_from_second) ** 2)
mae_third_from_second = np.mean(np.abs(y_third - y_third_pred_from_second))
ss_res_third = np.sum((y_third - y_third_pred_from_second) ** 2)
ss_tot_third = np.sum((y_third - np.mean(y_third)) ** 2)
r2_third_from_second = 1 - (ss_res_third / ss_tot_third) if ss_tot_third != 0 else 0
print("Metrics for Third Decay Predicted from Second Fit:")
print(f"MSE: {mse_third_from_second}")
print(f"MAE: {mae_third_from_second}")
print(f"R-squared: {r2_third_from_second}")

# Combine second and third decays (13-40 CTG) and fit
mask_combined_second_third = (repeats >= 13) & (repeats <= 40) & (frequencies > 0)
x_combined_st = repeats[mask_combined_second_third]
y_combined_st = np.log10(frequencies[mask_combined_second_third] + 1e-10)
result_combined_st = linregress(x_combined_st, y_combined_st)
print("Combined Second + Third Decay Fit:")
print(f"Slope: {result_combined_st.slope}")
print(f"Intercept: {result_combined_st.intercept}")
print(f"R-squared: {result_combined_st.rvalue**2}")
print(f"P-value: {result_combined_st.pvalue}")

# Predict combined second + third from first fit
y_combined_st_pred_from_first = result_first.intercept + result_first.slope * x_combined_st
# Calculate prediction metrics for combined decay from first fit
mse_combined_from_first = np.mean((y_combined_st - y_combined_st_pred_from_first) ** 2)
mae_combined_from_first = np.mean(np.abs(y_combined_st - y_combined_st_pred_from_first))
ss_res_combined = np.sum((y_combined_st - y_combined_st_pred_from_first) ** 2)
ss_tot_combined = np.sum((y_combined_st - np.mean(y_combined_st)) ** 2)
r2_combined_from_first = 1 - (ss_res_combined / ss_tot_combined) if ss_tot_combined != 0 else 0
print("Metrics for Combined Second + Third Decay Predicted from First Fit:")
print(f"MSE: {mse_combined_from_first}")
print(f"MAE: {mae_combined_from_first}")
print(f"R-squared: {r2_combined_from_first}")





# Use model functions to get best slope
result_opt = minimize_scalar(lambda s: exponential.Error(s, frequencies), bounds=(-1, 0), method='bounded')
best_slope = result_opt.x
min_error = result_opt.fun
print(f"Best slope from optimization: {best_slope}")
print(f"Minimum MSE: {min_error}")

# # Try different slopes
# slopes = np.linspace(-0.1, -0.01, 10)
# mses = [model.Error(s) for s in slopes]
# print("Slopes and their MSEs:")
# for s, m in zip(slopes, mses):
#     print(f"Slope {s}: MSE = {m}")

# Expected frequencies with best slope for 12-40 CTG
expected_freq_best = exponential.ModelExpectation(best_slope, frequencies, x=np.arange(12, 41))

# Update third decay prediction using best slope
y_third_pred_from_best = np.log10(frequencies[12] + 1e-10) + best_slope * (x_third - 12)
# Calculate updated metrics for third decay
mse_third_from_best = np.mean((y_third - y_third_pred_from_best) ** 2)
mae_third_from_best = np.mean(np.abs(y_third - y_third_pred_from_best))
ss_res_third_best = np.sum((y_third - y_third_pred_from_best) ** 2)
ss_tot_third_best = np.sum((y_third - np.mean(y_third)) ** 2)
r2_third_from_best = 1 - (ss_res_third_best / ss_tot_third_best) if ss_tot_third_best != 0 else 0
print("Metrics for Third Decay Predicted from Best Slope:")
print(f"MSE: {mse_third_from_best}")
print(f"MAE: {mae_third_from_best}")
print(f"R-squared: {r2_third_from_best}")

# Store all results in a single dictionary
results = {
    "first_fit": {"x": x_first.tolist(), "y": y_first.tolist(), "result": {"slope": result_first.slope, "intercept": result_first.intercept, "rvalue": result_first.rvalue, "pvalue": result_first.pvalue}, "filename": "first-decay-fit.png"},
    "second_fit": {"x": x_second.tolist(), "y": y_second.tolist(), "result": {"slope": result_second.slope, "intercept": result_second.intercept, "rvalue": result_second.rvalue, "pvalue": result_second.pvalue}, "filename": "second-decay-fit.png"},
    "third_fit": {"x": x_third.tolist(), "y": y_third.tolist(), "result": {"slope": result_third.slope, "intercept": result_third.intercept, "rvalue": result_third.rvalue, "pvalue": result_third.pvalue}, "filename": "third-decay-fit.png"},
    "second_pred": {"x": x_second.tolist(), "y_obs": y_second.tolist(), "y_pred": y_second_pred_from_first.tolist(), "filename": "prediction-second-from-first.png"},
    "third_pred": {"x": x_third.tolist(), "y_obs": y_third.tolist(), "y_pred": y_third_pred_from_second.tolist(), "filename": "prediction-third-from-second.png"},
    "third_pred_best": {"x": x_third.tolist(), "y_obs": y_third.tolist(), "y_pred": y_third_pred_from_best.tolist(), "filename": "prediction-third-from-best-slope.png"},
    "combined_fit": {"x": x_combined_st.tolist(), "y": y_combined_st.tolist(), "result": {"slope": result_combined_st.slope, "intercept": result_combined_st.intercept, "rvalue": result_combined_st.rvalue, "pvalue": result_combined_st.pvalue}, "filename": "second+third-fit.png"},
    "combined_pred": {"x": x_combined_st.tolist(), "y_obs": y_combined_st.tolist(), "y_pred": y_combined_st_pred_from_first.tolist(), "filename": "prediction-combined-from-first.png"},
    "metrics": {
        "second_pred": {"mse": mse_second_from_first, "mae": mae_second_from_first, "r2": r2_second_from_first},
        "third_pred": {"mse": mse_third_from_second, "mae": mae_third_from_second, "r2": r2_third_from_second},
        "third_pred_best": {"mse": mse_third_from_best, "mae": mae_third_from_best, "r2": r2_third_from_best},
        "combined_pred": {"mse": mse_combined_from_first, "mae": mae_combined_from_first, "r2": r2_combined_from_first}
    },
    "optimization": {"best_slope": best_slope, "min_error": min_error, "expected_freq": expected_freq_best.tolist(), "filename": "observed-vs-expected-best-slope.png"}
}

# Save results to a single JSON file
with open("analysis_results.json", "w") as f:
    json.dump(results, f)