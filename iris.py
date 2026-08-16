import numpy as np
import pandas as pd

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

COLUMN_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "target"
]


def transform_column(column: np.ndarray) -> np.ndarray:
    mean_value = np.mean(column)
    return np.where(column < mean_value, column * 2, column / 4)


df = pd.read_csv(
    DATASET_URL,
    header=None,
    names=COLUMN_NAMES
).dropna()

print(f"Dataset loaded successfully. Shape: {df.shape}")

target_column = df.columns[-1]
target = df[target_column]
features = df.iloc[:, :-1]

print(f"Target column identified: '{target_column}'")
print("Target classes:", target.unique())

data = features.to_numpy(dtype=float)

print(f"Feature matrix shape: {data.shape}")
print(f"Number of dimensions: {data.ndim}")
print(f"Is 2D array: {data.ndim == 2}")

first_column = data[:, 0]

mean_value = np.mean(first_column)
median_value = np.median(first_column)
std_value = np.std(first_column)

print("Statistics for the first column:")
print(f"Mean: {mean_value:.4f}")
print(f"Median: {median_value:.4f}")
print(f"Standard deviation: {std_value:.4f}")

rng = np.random.default_rng(seed=42)

nan_flat_indices = rng.choice(
    data.size,
    size=20,
    replace=False
)

nan_rows, nan_cols = np.unravel_index(
    nan_flat_indices,
    data.shape
)

data_with_nan = data.copy()
data_with_nan[nan_rows, nan_cols] = np.nan

print(f"Inserted {np.isnan(data_with_nan).sum()} NaN values into random unique positions.")

nan_positions_first_column = np.where(
    np.isnan(data_with_nan[:, 0])
)[0]

print("Positions of NaN values in the first column:")
print(nan_positions_first_column)

data_cleaned = np.nan_to_num(
    data_with_nan,
    nan=0.0
)

print(f"After replacement, remaining NaN values: {np.isnan(data_cleaned).sum()}")

filtered_data = data_cleaned[
    (data_cleaned[:, 2] > 1.5) &
    (data_cleaned[:, 0] < 5.0)
]

print(f"iltered array shape: {filtered_data.shape}")
print("First rows of filtered data:")
print(filtered_data[:5])

left_part, right_part = np.hsplit(
    data_cleaned,
    2
)

print("Array split into two equal parts:")
print(f"Left part shape: {left_part.shape}")
print(f"Right part shape: {right_part.shape}")

left_sorted = left_part[
    np.argsort(left_part[:, 0])
]

right_sorted = right_part[
    np.argsort(right_part[:, 0])[::-1]
]

print("Both parts have been sorted successfully.")
print("Left part: ascending order by the first column.")
print("Right part: descending order by the first column.")

combined_data = np.hstack(
    (left_sorted, right_sorted)
)

print(f"Combined array shape: {combined_data.shape}")

unique_values, counts = np.unique(
    combined_data,
    return_counts=True
)

print("Unique values and their frequencies:")
for value, count in zip(unique_values, counts):
    print(f"{value}: {count}")

most_common_index = np.argmax(counts)
most_common_value = unique_values[most_common_index]
most_common_count = counts[most_common_index]

print(f"Most frequent value: {most_common_value}")
print(f"Occurrences: {most_common_count}")

third_column_before = combined_data[:, 2].copy()

combined_data[:, 2] = transform_column(
    combined_data[:, 2]
)

print("Third column transformed successfully.")
print("First 10 values before transformation:")
print(third_column_before[:10])
print("First 10 values after transformation:")
print(combined_data[:10, 2])

print("Task completed successfully.")