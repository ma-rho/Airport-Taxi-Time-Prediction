
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load the dataset before PCA
# This lets us keep the aircraft IDs when checking unusual taxi times

input_file = Path("reduced_features.csv")
output_dir = Path("quality_review_A7")

output_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

print("Dataset loaded:", df.shape)

# Check that the columns we need are available

required_columns = ["id", "type", "taxi_time"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Make sure taxi times are stored as numbers
# Invalid text values will become missing values for review

df["taxi_time"] = pd.to_numeric(
    df["taxi_time"],
    errors="coerce"
)

# Check for duplicate aircraft movement IDs
# These may need reviewing if the same movement appears twice

duplicate_ids = df.duplicated(
    subset=["id"],
    keep=False
)

duplicates = df.loc[duplicate_ids].copy()

duplicates.to_csv(
    output_dir / "duplicate_ids.csv",
    index=False
)

# Set a threshold for investigating unusually long taxi times
# This is only a review threshold, not an automatic removal rule

long_taxi_threshold = 120

# Identify records that need checking

missing_time = df["taxi_time"].isna()

negative_time = df["taxi_time"] < 0

zero_time = df["taxi_time"] == 0

long_time = df["taxi_time"] > long_taxi_threshold

flagged_mask = (
    missing_time
    | negative_time
    | zero_time
    | long_time
)

# Create a separate file containing the suspicious records

flagged = df.loc[flagged_mask].copy()

# Explain why each record was flagged
# This will make it easier to review the original aircraft movements

def identify_issue(value):

    if pd.isna(value):
        return "Missing or invalid taxi time"

    if value < 0:
        return "Negative taxi time"

    if value == 0:
        return "Zero taxi time"

    if value > long_taxi_threshold:
        return "Unusually long taxi time"

    return "No issue"

flagged["quality_issue"] = flagged["taxi_time"].apply(
    identify_issue
)

# Add empty review columns
# The group can fill these in after checking the original data

flagged["review_decision"] = ""
flagged["verified_taxi_time"] = np.nan
flagged["review_notes"] = ""

flagged.to_csv(
    output_dir / "taxi_time_review_A7.csv",
    index=False
)

# Save a summary of the issues found

summary = pd.DataFrame({
    "Check": [
        "Total observations",
        "Missing or invalid taxi times",
        "Negative taxi times",
        "Zero taxi times",
        "Taxi times over 120 minutes",
        "Total flagged observations",
        "Rows with duplicate IDs"
    ],
    "Count": [
        len(df),
        int(missing_time.sum()),
        int(negative_time.sum()),
        int(zero_time.sum()),
        int(long_time.sum()),
        int(flagged_mask.sum()),
        int(duplicate_ids.sum())
    ]
})

summary.to_csv(
    output_dir / "taxi_time_quality_summary_A7.csv",
    index=False
)

# Look at the distribution of taxi times
# We use positive durations up to the review threshold here
# so the extreme values do not make the histogram unreadable

plot_data = df.loc[
    (df["taxi_time"] > 0)
    & (df["taxi_time"] <= long_taxi_threshold),
    "taxi_time"
]

plt.figure(figsize=(9, 5))

plt.hist(
    plot_data,
    bins=40,
    edgecolor="black",
    alpha=0.75
)

plt.xlabel("Taxi Time (minutes)")
plt.ylabel("Number of Aircraft")
plt.title("Taxi Time Distribution - Group A7")

plt.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()

plt.savefig(
    output_dir / "taxi_time_distribution_A7.png",
    dpi=300
)

plt.close()

# Save useful descriptive statistics for the group to inspect

statistics = df["taxi_time"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

statistics.to_csv(
    output_dir / "taxi_time_statistics_A7.csv",
    header=["Value"]
)

print("\nData-quality checks completed.")
print(summary.to_string(index=False))

print("\nReview files saved in:", output_dir.resolve())