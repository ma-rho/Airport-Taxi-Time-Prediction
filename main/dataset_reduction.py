
import pandas as pd

df = pd.read_csv("features.csv")

df["date"] = pd.to_datetime(
    df["id"].str.extract(
        r"^(\d{2}-[A-Za-z]{3}-\d{4})"
    )[0],
    format="%d-%b-%Y",
    errors="coerce"
)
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
