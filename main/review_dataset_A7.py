
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. FILES AND SETTINGS
# ============================================================

review_file = Path("quality_review_A7/taxi_time_review_A7.csv")
source_file = Path("snapped.csv")
base_file = Path("reduced_features.csv")

output_dir = Path("quality_review_A7")
output_dir.mkdir(exist_ok=True)

decision_file = output_dir / "taxi_time_decisions_A7.csv"
summary_file = output_dir / "taxi_time_decision_summary_A7.csv"
excluded_file = output_dir / "excluded_records_A7.csv"
final_file = Path("reduced_features_cleaned_A7.csv")

# Column names in the review and modelling datasets
id_column = "id"
taxi_column = "taxi_time"

# Column names in snapped.csv
source_id_column = "flight_id"
start_column = "t1"
end_column = "t2"

# Review thresholds
long_taxi_threshold = 120
time_tolerance = 0.01


# ============================================================
# 2. LOAD THE DATASETS
# ============================================================

for file_path in [review_file, source_file, base_file]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

review_df = pd.read_csv(review_file)
source_df = pd.read_csv(source_file)
base_df = pd.read_csv(base_file)

print("Files loaded successfully.")
print("Flagged records:", len(review_df))
print("Snapped records:", len(source_df))
print("Modelling records:", len(base_df))


# Check that the required columns are present

for name, dataset, required in [
    ("Review file", review_df, [id_column, taxi_column]),
    ("Snapped file", source_df,
     [source_id_column, start_column, end_column]),
    ("Modelling file", base_df, [id_column, taxi_column])
]:

    missing = [
        col for col in required
        if col not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )


# Standardise IDs and numeric values

for dataset in [review_df, base_df]:
    dataset[id_column] = (
        dataset[id_column].astype("string").str.strip()
    )
    dataset[taxi_column] = pd.to_numeric(
        dataset[taxi_column],
        errors="coerce"
    )

source_df[source_id_column] = (
    source_df[source_id_column]
    .astype("string")
    .str.strip()
)

source_df[start_column] = pd.to_numeric(
    source_df[start_column],
    errors="coerce"
)

source_df[end_column] = pd.to_numeric(
    source_df[end_column],
    errors="coerce"
)


# ============================================================
# 3. CALCULATE CANDIDATE TAXI TIMES FROM SNAPPED DATA
# ============================================================

# Each flight has multiple snapped route segments.
# We group the segments by flight ID and calculate the time
# between the earliest segment start and latest segment end.
#
# This is a candidate movement duration. It must be checked
# against the feature-extraction method before being accepted
# as an independently verified taxi time.

valid_timestamps = source_df.dropna(
    subset=[source_id_column, start_column, end_column]
).copy()

valid_timestamps = valid_timestamps.loc[
    valid_timestamps[end_column] >= valid_timestamps[start_column]
].copy()

source_summary = (
    valid_timestamps.groupby(source_id_column)
    .agg(
        first_t1=(start_column, "min"),
        last_t2=(end_column, "max"),
        segment_count=(end_column, "size")
    )
    .reset_index()
)

source_summary["source_taxi_time"] = (
    source_summary["last_t2"] -
    source_summary["first_t1"]
) / 60

source_summary = source_summary.rename(
    columns={source_id_column: id_column}
)

# Check for IDs that have multiple distinct source records.
# These are not automatically used for correction.

duplicate_source_ids = set(
    source_df.loc[
        source_df.duplicated(source_id_column, keep=False),
        source_id_column
    ].dropna()
)

# Note: repeated flight_id values are expected in snapped.csv
# because each flight has multiple route segments. The grouping
# above is intentional; it is not a duplicate-flight error.


# ============================================================
# 4. MATCH THE REVIEW RECORDS WITH THE SOURCE DURATIONS
# ============================================================

review_results = review_df.merge(
    source_summary[
        [id_column, "source_taxi_time", "segment_count"]
    ],
    on=id_column,
    how="left"
)

review_results["source_match"] = (
    review_results["source_taxi_time"].notna()
)

review_results["recommended_decision"] = ""
review_results["verified_taxi_time"] = np.nan
review_results["review_notes"] = ""


# ============================================================
# 5. MAKE A PROVISIONAL DECISION FOR EACH RECORD
# ============================================================

def review_record(row):

    original = row[taxi_column]
    source = row["source_taxi_time"]
    aircraft_id = row[id_column]

    if pd.isna(source):
        return (
            "MANUAL_REVIEW",
            np.nan,
            "No usable snapped timestamps were found for this "
            "flight ID. Check the original movement data."
        )

    if source <= 0 or not np.isfinite(source):
        return (
            "MANUAL_REVIEW",
            np.nan,
            f"The calculated source duration is invalid "
            f"({source}). Check the timestamps and route segments."
        )

    if pd.isna(original) or original <= 0:

        return (
            "CORRECT",
            source,
            f"The original taxi time is missing or non-positive. "
            f"The snapped timestamps produce a candidate duration "
            f"of {source:.3f} minutes. Check the calculation "
            f"against the original feature-extraction method "
            f"before approving the correction."
        )

    difference = abs(original - source)

    # Unusually long durations are never automatically accepted
    # or corrected solely because they match the snapped data.

    if original > long_taxi_threshold:

        if difference <= time_tolerance:
            return (
                "MANUAL_REVIEW",
                np.nan,
                f"The snapped timestamps produce the same unusually "
                f"long duration ({source:.3f} minutes). This may "
                f"reflect a genuine long interval or a trajectory "
                f"processing issue. Inspect the original movement."
            )

        if source > long_taxi_threshold:
            return (
                "MANUAL_REVIEW",
                np.nan,
                f"Both durations exceed {long_taxi_threshold} "
                f"minutes but disagree. Original: {original:.3f}; "
                f"snapped candidate: {source:.3f} minutes. "
                f"Investigate the timestamps and route segments."
            )

        return (
            "MANUAL_REVIEW",
            np.nan,
            f"The original duration is {original:.3f} minutes, "
            f"while the snapped candidate is {source:.3f} minutes. "
            f"The discrepancy needs investigation before correction."
        )

    # For ordinary durations, compare the original and candidate.

    if difference <= time_tolerance:

        return (
            "KEEP",
            original,
            f"The original duration ({original:.3f} minutes) "
            f"matches the snapped timestamp calculation within "
            f"{time_tolerance} minutes. Retain provisionally."
        )

    return (
        "MANUAL_REVIEW",
        np.nan,
        f"The original duration ({original:.3f} minutes) and "
        f"snapped candidate ({source:.3f} minutes) disagree. "
        f"Check the original feature-extraction calculation."
    )


decisions = review_results.apply(
    review_record,
    axis=1,
    result_type="expand"
)

decisions.columns = [
    "recommended_decision",
    "verified_taxi_time",
    "review_notes"
]

review_results[
    [
        "recommended_decision",
        "verified_taxi_time",
        "review_notes"
    ]
] = decisions


# ============================================================
# 6. PREPARE THE COMPLETE DECISION LOG
# ============================================================

review_results["review_status"] = np.where(
    review_results["recommended_decision"] == "MANUAL_REVIEW",
    "Group investigation required",
    "Awaiting group approval"
)

review_results.to_csv(
    decision_file,
    index=False
)


# ============================================================
# 7. APPLY DECISIONS TO THE MODELLING DATASET
# ============================================================

final_df = base_df.copy()

final_df["quality_decision"] = "NOT_FLAGGED"
final_df["quality_review_notes"] = ""

# Build a lookup using the review file.
# Only unique IDs can be applied automatically.

unique_reviews = review_results.drop_duplicates(
    subset=id_column,
    keep=False
)

decision_lookup = unique_reviews.set_index(id_column)

for index, row in final_df.iterrows():

    aircraft_id = row[id_column]

    if aircraft_id not in decision_lookup.index:
        continue

    decision = decision_lookup.loc[aircraft_id]

    recommendation = decision["recommended_decision"]
    notes = decision["review_notes"]

    final_df.at[index, "quality_decision"] = recommendation
    final_df.at[index, "quality_review_notes"] = notes

    if recommendation == "KEEP":
        # Keep the existing taxi time.
        pass

    elif recommendation == "CORRECT":

        replacement = decision["verified_taxi_time"]

        if pd.notna(replacement) and replacement > 0:
            final_df.at[index, taxi_column] = replacement
        else:
            final_df.at[index, "quality_decision"] = "MANUAL_REVIEW"
            final_df.at[index, "quality_review_notes"] = (
                "No valid replacement was available. "
                "Original taxi time retained."
            )

    elif recommendation == "MANUAL_REVIEW":
        # Keep the original taxi time and record the reason.
        pass

    elif recommendation == "EXCLUDE":
        # Exclusion is applied in the next section.
        pass


# ============================================================
# 8. REMOVE ONLY EXCLUDED RECORDS
# ============================================================

excluded_df = final_df.loc[
    final_df["quality_decision"] == "EXCLUDE"
].copy()

final_df = final_df.loc[
    final_df["quality_decision"] != "EXCLUDE"
].copy()

# Save excluded records separately.

excluded_df.to_csv(
    excluded_file,
    index=False
)

# Save the new modelling dataset.
# MANUAL_REVIEW records remain in this file.

final_df.to_csv(
    final_file,
    index=False
)


# ============================================================
# 9. SAVE DECISION SUMMARIES
# ============================================================

summary = (
    review_results["recommended_decision"]
    .value_counts()
    .reindex(
        ["KEEP", "CORRECT", "MANUAL_REVIEW", "EXCLUDE"],
        fill_value=0
    )
    .rename_axis("Recommended decision")
    .reset_index(name="Number of records")
)

summary.to_csv(
    summary_file,
    index=False
)

applied_summary = (
    final_df["quality_decision"]
    .value_counts()
    .rename_axis("Applied decision")
    .reset_index(name="Number of records")
)

applied_summary.to_csv(
    output_dir / "final_dataset_summary_A7.csv",
    index=False
)


# ============================================================
# 10. FINAL CHECKS
# ============================================================

print("\n========== REVIEW COMPLETED ==========")

print("\nRecommendations for flagged records:")
print(summary.to_string(index=False))

print("\nOriginal dataset size:", len(base_df))
print("Final dataset size:", len(final_df))
print("Records excluded:", len(excluded_df))

print(
    "Manual-review records retained:",
    (final_df["quality_decision"] == "MANUAL_REVIEW").sum()
)

print(
    "Missing taxi times in final dataset:",
    final_df[taxi_column].isna().sum()
)

print(
    "Negative taxi times in final dataset:",
    (final_df[taxi_column] < 0).sum()
)

print("\nNew modelling dataset:")
print(final_file.resolve())

print("\nFull decision log:")
print(decision_file.resolve())

print("\nExcluded records:")
print(excluded_file.resolve())

print("\nReview summary:")
print(summary_file.resolve())

print(
    "\nOnly EXCLUDE records were removed. "
    "MANUAL_REVIEW records were retained."
)
