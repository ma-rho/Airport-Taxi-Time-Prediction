
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


# Load the PCA datasets we prepared earlier
# These contain the five principal components and the taxi time values

train_df = pd.read_csv("train_reduced_gA7.csv")
val_df = pd.read_csv("validation_reduced_gA7.csv")
test_df = pd.read_csv("test_reduced_gA7.csv")

# Use the five components from PCA as our input features
# Taxi time is kept separate because it is what we want to predict

feature_cols = ["PC1", "PC2", "PC3", "PC4", "PC5"]

X_train = train_df[feature_cols]
y_train = train_df["taxi_time"]

X_val = val_df[feature_cols]
y_val = val_df["taxi_time"]

X_test = test_df[feature_cols]
y_test = test_df["taxi_time"]


# Check that the input features do not contain missing or infinite values
# These can cause problems when the neural network starts training

for name, features in [
    ("Training", X_train),
    ("Validation", X_val),
    ("Testing", X_test)
]:
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            f"{name} features contain missing or infinite values."
        )


# Check the taxi time values for anything unusual
# Negative taxi times are not physically possible, so they need reviewing
# We also flag journeys over 120 minutes in case they contain errors

for name, target in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    if not np.isfinite(target.to_numpy()).all():
        raise ValueError(
            f"{name} taxi times contain invalid values."
        )

    negative_count = (target < 0).sum()
    long_count = (target > 120).sum()

    print(f"\n{name} dataset:")
    print(f"Observations: {len(target)}")
    print(f"Negative taxi times: {negative_count}")
    print(f"Taxi times over 120 minutes: {long_count}")


# Scale the PCA components before passing them into the network
# Although PCA centres the data, the components can have different variances
# Scaling them helps the network learn without favouring larger-valued inputs

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# Set up the neural network using our proposed configuration
# The network has two hidden layers containing 64 and 32 neurons
# ReLU is used for activation, while Adam updates the network weights
# Early stopping helps stop training when improvement levels off

nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=0.01,
    batch_size=32,
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
    verbose=True
)


# Train the network using the training data
# The validation and test datasets are kept separate at this stage

print("\nTraining neural network...")

nn_model.fit(X_train_scaled, y_train)

print("\nTraining completed.")

# Calculate MRE (Mean Relative Error) for the test dataset
def calculate_mre(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    # Relative error is undefined when the actual taxi time is zero
    valid = actual > 0

    if not np.any(valid):
        return np.nan

    relative_errors = (
        np.abs(actual[valid] - predicted[valid])
        / actual[valid]
    )

    return np.mean(relative_errors) * 100


# Calculate how well the network predicts taxi time
# RMSE and MAE show the size of prediction errors in minutes
# R2 helps us compare the predictions against a mean-value baseline

def evaluate_model(model, X, y, dataset_name):
    predictions = model.predict(X)

    rmse = np.sqrt(mean_squared_error(y, predictions))
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    metrics = {
        "Dataset": dataset_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }

    mre = calculate_mre(y, predictions)
    print(f"\n{dataset_name} dataset MRE: {mre:.2f}%")

    return predictions, metrics


# Check the network's performance on all three datasets
# Comparing them can help us spot possible overfitting

train_preds, train_metrics = evaluate_model(
    nn_model, X_train_scaled, y_train, "Training"
)

val_preds, val_metrics = evaluate_model(
    nn_model, X_val_scaled, y_val, "Validation"
)

test_preds, test_metrics = evaluate_model(
    nn_model, X_test_scaled, y_test, "Testing"
)


# Save the evaluation metrics in one CSV file
# This makes it easier to compare the results later

metrics_df = pd.DataFrame([
    train_metrics,
    val_metrics,
    test_metrics
])

metrics_df.to_csv("nn_metrics.csv", index=False)

print("\nModel performance:")
print(metrics_df.round(4))

# Save the actual and predicted taxi times
# We also calculate the error for each prediction to help with further analysis

def save_predictions(actual, predicted, filename):
    results = pd.DataFrame({
        "Actual_Taxi_Time": np.asarray(actual),
        "Predicted_Taxi_Time": np.asarray(predicted)
    })

    results["Error"] = (
        results["Predicted_Taxi_Time"]
        - results["Actual_Taxi_Time"]
    )

    results["Absolute_Error"] = results["Error"].abs()

    results.to_csv(filename, index=False)


save_predictions(
    y_train,
    train_preds,
    "nn_train_predictions.csv"
)

save_predictions(
    y_val,
    val_preds,
    "nn_validation_predictions.csv"
)

save_predictions(
    y_test,
    test_preds,
    "nn_test_predictions.csv"
)

# Plot the actual taxi times against the predicted values
# Predictions closer to the dashed line have smaller errors

lower = min(y_test.min(), test_preds.min())
upper = max(y_test.max(), test_preds.max())

plt.figure(figsize=(7, 6))

plt.scatter(
    y_test,
    test_preds,
    alpha=0.6,
    color="teal",
    edgecolors="black"
)

plt.plot(
    [lower, upper],
    [lower, upper],
    "r--",
    linewidth=2,
    label="Perfect prediction"
)

plt.xlabel("Actual Taxi Time (minutes)")
plt.ylabel("Predicted Taxi Time (minutes)")
plt.title("Neural Network: Actual vs Predicted Taxi Time")

plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

plt.savefig(
    "nn_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# Plot the training loss to see how the network learned over time
# A decreasing loss means the network is reducing its training errors
# However, this does not always mean it will perform well on unseen data

plt.figure(figsize=(7, 5))

plt.plot(
    nn_model.loss_curve_,
    label="Training loss"
)

plt.xlabel("Training iteration")
plt.ylabel("Loss")
plt.title("Neural Network Training Loss")

plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

plt.savefig(
    "nn_training_loss.png",
    dpi=300
)

plt.close()


# Print the saved files so we can confirm the script finished

print("\nFiles saved:")
print("nn_metrics.csv")
print("nn_train_predictions.csv")
print("nn_validation_predictions.csv")
print("nn_test_predictions.csv")
print("nn_actual_vs_predicted.png")
print("nn_training_loss.png")

print("\nNeural network script finished.")
