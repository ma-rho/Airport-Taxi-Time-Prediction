
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
input_file = folder / "features_clean.csv"

print("Loading dataset from:", input_file)
df = pd.read_csv(input_file)

df["date"] = pd.to_datetime(
    df["id"].str.extract(
        r"^(\d{2}-[A-Za-z]{3}-\d{4})"
    )[0],
    format="%d-%b-%Y",
    errors="coerce"
)
print("\nAvailable dataset dates:")
print("Earliest date:", df["date"].min())
print("Latest date:", df["date"].max())

print("\nObservations per date:")
print(df["date"].value_counts().sort_index())

print("\nTotal observations:", len(df))

# selected date range for the dataset reduction
start = pd.Timestamp("2021-10-15")
end = pd.Timestamp("2021-10-21")

week = df[df["date"].between(start, end)].copy()

# Verify the selected dataset
print("Unrecognised dates:", df["date"].isna().sum())

assert not week.empty, "No records found in the selected period."
assert len(week) <= 2500, "Dataset exceeds the coursework limit."

print("Selected date range:", start.date(), "to", end.date())

# Remove the temporary date column
selected_dataset = week.drop(columns=["date"])

# Save the selected dataset
selected_dataset.to_csv("reduced_features.csv", index=False)

# Confirm successful saving
print("\nDataset saved successfully as reduced_features.csv")
print("Total observations:", len(selected_dataset))
print("Total columns:", selected_dataset.shape[1])
