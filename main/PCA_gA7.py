
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# Load the datasets we prepared earlier
train_df = pd.read_csv("train_preprocessed.csv")
val_df = pd.read_csv("validation_preprocessed.csv")
test_df = pd.read_csv("test_preprocessed.csv")

print("Original dataset sizes:")
print(f"Training:   {train_df.shape}")
print(f"Validation: {val_df.shape}")
print(f"Testing:    {test_df.shape}")


# Check that all three datasets contain the taxi time column
for name, dataset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    if "taxi_time" not in dataset.columns:
        raise ValueError(
            f"{name} dataset is missing the taxi_time column."
        )

# Make sure the columns match before applying PCA
if list(train_df.columns) != list(val_df.columns):
    raise ValueError(
        "Training and validation columns do not match."
    )

if list(train_df.columns) != list(test_df.columns):
    raise ValueError(
        "Training and testing columns do not match."
    )

print("\nDataset columns checked successfully.")


# Separate the input features from the taxi time values
# We only want PCA to work on the predictors, not the target
feature_cols = [
    col for col in train_df.columns
    if col != "taxi_time"
]

X_train = train_df[feature_cols]
y_train = train_df["taxi_time"]

X_val = val_df[feature_cols]
y_val = val_df["taxi_time"]

X_test = test_df[feature_cols]
y_test = test_df["taxi_time"]


# Check for missing or infinite values that could cause PCA to fail
for name, features in [
    ("Training", X_train),
    ("Validation", X_val),
    ("Testing", X_test)
]:
    values = features.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} features contain missing or infinite values."
        )

print("All feature matrices are ready for PCA.")


# Start by running PCA with all available components
# This helps us see how much variance each component explains
# We only fit PCA on the training data to avoid data leakage
pca_full = PCA()
pca_full.fit(X_train)

explained_variance = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\n--- PCA Explained Variance ---")

# Print the variance explained by each PC and the running total
for i, (variance, cumulative) in enumerate(
    zip(explained_variance, cumulative_variance),
    start=1
):
    print(
        f"PC{i}: "
        f"Variance = {variance * 100:.2f}% | "
        f"Cumulative = {cumulative * 100:.2f}%"
    )


# Try keeping five principal components for now
# We can review this number after checking the variance results
n_components = 5

# Check that we are not asking for more components than PCA can produce
max_components = min(X_train.shape)

if not 1 <= n_components <= max_components:
    raise ValueError(
        f"Choose between 1 and {max_components} components."
    )

print(
    f"\nVariance retained by {n_components} components: "
    f"{cumulative_variance[n_components - 1] * 100:.2f}%"
)


# Fit the PCA model using the chosen number of components
# The validation and test data use the same fitted transformation
pca_model = PCA(n_components=n_components)

X_train_pca = pca_model.fit_transform(X_train)
X_val_pca = pca_model.transform(X_val)
X_test_pca = pca_model.transform(X_test)

print("\nPCA transformation completed.")


# Name the new columns PC1, PC2, PC3, etc.
pca_col_names = [
    f"PC{i+1}" for i in range(n_components)
]

# Put the transformed values into separate dataframes
# Add taxi_time back because we will need it for model training
train_reduced = pd.DataFrame(
    X_train_pca,
    columns=pca_col_names
)
train_reduced["taxi_time"] = y_train.to_numpy()

val_reduced = pd.DataFrame(
    X_val_pca,
    columns=pca_col_names
)
val_reduced["taxi_time"] = y_val.to_numpy()

test_reduced = pd.DataFrame(
    X_test_pca,
    columns=pca_col_names
)
test_reduced["taxi_time"] = y_test.to_numpy()


# Set the group number used in the coursework filenames
# Replace X with our actual group number
group_number = "A7"

train_filename = f"train_reduced_g{group_number}.csv"
val_filename = f"validation_reduced_g{group_number}.csv"
test_filename = f"test_reduced_g{group_number}.csv"

# Save the reduced datasets so we can use them for the ML models
train_reduced.to_csv(train_filename, index=False)
val_reduced.to_csv(val_filename, index=False)
test_reduced.to_csv(test_filename, index=False)


# Print a short summary to check that everything ran properly
print("\n--- PCA Results ---")

print(f"Original feature count: {X_train.shape[1]}")
print(f"Retained components: {n_components}")

print(
    f"Total explained variance: "
    f"{sum(pca_model.explained_variance_ratio_) * 100:.2f}%"
)

print("\nSaved CSV files:")
print(f"{train_filename}: {train_reduced.shape}")
print(f"{val_filename}: {val_reduced.shape}")
print(f"{test_filename}: {test_reduced.shape}")

# Keep the main PCA results together for easier reference

pca_summary = pd.DataFrame([{
    "Original_Features": X_train.shape[1],
    "Selected_Components": n_components,
    "Retained_Variance_Percent":
        pca_model.explained_variance_ratio_.sum() * 100,
    "Information_Loss_Percent":
        (1 - pca_model.explained_variance_ratio_.sum()) * 100,
    "Training_Observations": len(X_train),
    "Validation_Observations": len(X_val),
    "Testing_Observations": len(X_test)
}])

pca_summary.to_csv("pca_summary.csv", index=False)

# Save the variance explained by each principal component
# This will help us compare how much information each PC keeps

variance_results = pd.DataFrame({
    "Component": [
        f"PC{i+1}" for i in range(len(explained_variance))
    ],
    "Explained_Variance_Percent": explained_variance * 100,
    "Cumulative_Variance_Percent": cumulative_variance * 100
})

variance_results.to_csv(
    "pca_explained_variance.csv",
    index=False
)


print("\nPCA processing finished successfully.")

# Save the contribution of each original feature to the PCs
# The rows are the original features and the columns are the PCs

loadings = pd.DataFrame(
    pca_model.components_.T,
    index=feature_cols,
    columns=[
        f"PC{i+1}" for i in range(pca_model.n_components_)
    ]
)

loadings.index.name = "Feature"

loadings.to_csv("pca_loadings.csv")
