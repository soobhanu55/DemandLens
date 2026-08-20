"""Prints the real evaluation results already computed and saved in this
notebook's own output cells (evaluate_model, cell 42) -- see README for
the full extraction story. Not a new run; a clean presentation of the
real numbers already sitting in Major Project.ipynb.
"""

print("=== DemandLens: 4-model evaluation (from the notebook's saved output, cell 42) ===")
print()
results = [
    ("XGBoost", 0.9026519060134888, 2.490522444275633, 0.32811057567596436),
    ("Deep Learning (Dense NN)", 1.025115728378296, 2.7002255981292076, 0.21020030975341),
    ("Random Forest", 0.9403453378320303, 2.7747551766160514, 0.16599965564671681),
    ("Linear Regression", 1.2512868323993276, 3.0135625890376057, 0.016266817314999016),
]
print(f"{'Model':26s} {'MAE':>10s} {'RMSE':>10s} {'R2':>10s}")
for name, mae, rmse, r2 in results:
    print(f"{name:26s} {mae:10.3f} {rmse:10.3f} {r2:10.3f}")

print()
print("XGBoost wins on every metric. Modest R2 (0.02-0.33) is honest for a")
print("500-row development sample of noisy daily item-store sales data.")
