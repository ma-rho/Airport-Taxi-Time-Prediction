
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# LOAD DATASET

df = pd.read_csv("reduced_features_cleaned_A7.csv")

print("Original dataset shape:", df.shape)

# SELECT INPUT FEATURES

numeric_features = [
    "shortest path",
    "NDepDep",
    "NDepArr",
    "NArrDep",
    "NArrArr"
]

categorical_features = [
    "type",
    "rwy_num"
]

selected_features = numeric_features + categorical_features

X = df[selected_features].copy()
y = df["taxi_time"].copy()

# Convert unknown runway values to missing values
X["rwy_num"] = X["rwy_num"].replace(-1, np.nan)

# Convert valid runway numbers into categorical strings
X["rwy_num"] = X["rwy_num"].apply(
    lambda value: str(int(value)) if pd.notna(value) else np.nan
)

# ==========================================
# 3. SPLIT DATASET: 70 / 20 / 10
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=1/3,
    random_state=42
)

# PREPROCESS NUMERICAL FEATURES

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# PREPROCESS CATEGORICAL FEATURES

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# COMBINE PREPROCESSING

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply same transformation to validation and test
X_validation_processed = preprocessor.transform(X_validation)
X_test_processed = preprocessor.transform(X_test)

# CONVERT RESULTS TO DATAFRAMES

feature_names = preprocessor.get_feature_names_out()

train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

validation_df = pd.DataFrame(
    X_validation_processed,
    columns=feature_names
)

test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Add target values with matching row order
train_df["taxi_time"] = y_train.to_numpy()
validation_df["taxi_time"] = y_validation.to_numpy()
test_df["taxi_time"] = y_test.to_numpy()

#SAVE RESULTS AS CSV

train_df.to_csv("train_preprocessed.csv", index=False)
validation_df.to_csv("validation_preprocessed.csv", index=False)
test_df.to_csv("test_preprocessed.csv", index=False)

print("\nCSV files saved successfully!")

print("\nTraining:", train_df.shape)
print("Validation:", validation_df.shape)
print("Testing:", test_df.shape)

print("\nProcessed feature names:")
print(feature_names)
