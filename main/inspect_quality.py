
import pandas as pd

# Load the selected Manchester Airport dataset
df = pd.read_csv("reduced_features.csv")

# Identify questionable taxi-time records
negative = df["taxi_time"] < 0
zero = df["taxi_time"] == 0
very_long = df["taxi_time"] > 120

flagged = df.loc[
    negative | zero | very_long
].copy()

# Add a reason for each flag
def identify_issue(value):
    if value < 0:
        return "Negative duration"
    elif value == 0:
        return "Zero duration"
    elif value > 120:
        return "Over 120 minutes - investigate"
    return "No issue"

flagged["quality_issue"] = flagged["taxi_time"].apply(
    identify_issue
)

# Save records for manual review
flagged.to_csv("taxi_time_review.csv", index=False)

print("Total records:", len(df))
print("Flagged records:", len(flagged))
print("Negative:", negative.sum())
print("Zero:", zero.sum())
print("Over 120 minutes:", very_long.sum())

print("\nMissing values:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\nConstant columns:")
print(df.columns[df.nunique(dropna=False) <= 1].tolist())

print("\nReview file saved: taxi_time_review.csv")
