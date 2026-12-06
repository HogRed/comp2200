"""
intro_numpy_ml_fundamentals.py

A gentle walkthrough of core NumPy operations.

"""

import numpy as np

print("\nWelcome to the NumPy Fundamentals Script for Intro to ML.")
print("We'll walk through a few core ideas you'll use all semester.\n")

# Section 1 – Arrays & Shapes (our basic data container)
print("=" * 70)
print("Section 1 – Arrays & Shapes (our basic data container)")
print("\n")

print("In machine learning, almost everything we touch is a NumPy array.")
print("Think of it as the 'language' your models speak.\n")

# 1D array – like a single feature vector
array_1d = np.array([10, 20, 30, 40, 50])
print("1D array (feature vector):", array_1d)
print("Shape of this array:", array_1d.shape, "(one row of 5 numbers)\n")

# 2D array – like a small dataset: rows = samples, columns = features
array_2d = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])
print("2D array (tiny dataset):\n", array_2d)
print("Shape of this array:", array_2d.shape, "(3 rows, 3 columns)\n")

print("Accessing elements:")
print("  First row:", array_2d[0, :])
print("  Second column:", array_2d[:, 1])
print("  Element at row 2, col 3:", array_2d[1, 2], "\n")

print("Reshaping is HUGE in ML:")
reshaped = array_1d.reshape(5, 1)
print("Original 1D shape:", array_1d.shape)
print("Reshaped to column vector (5,1):\n", reshaped, "\n")

print("Models often expect shapes like (n_samples, n_features).")
print("Being comfortable with shapes is half the battle in ML.\n")


# Section 2 – Aggregations & Axes (summaries of data)

print("=" * 70)
print("Section 2 – Aggregations & Axes (summaries of data)")
print("\n")

print("Here we practice computing summaries over arrays.")
print("Think: means, sums, minimums – things we use all the time.\n")

data = np.array([
    [60, 70, 80],
    [90, 85, 88],
    [75, 95, 82]
])
print("Exam scores (rows = students, cols = exams):\n", data, "\n")

print("Overall average score:", data.mean())
print("Minimum score in the whole class:", data.min())
print("Maximum score in the whole class:", data.max(), "\n")

print("Average per student (row-wise mean):")
print("  data.mean(axis=1) ->", data.mean(axis=1), "\n")

print("Average per exam (column-wise mean):")
print("  data.mean(axis=0) ->", data.mean(axis=0), "\n")

print("axis=0 means 'go down the rows', axis=1 means 'go across columns'.")
print("In ML, we often do: mean per feature (axis=0) or mean per sample (axis=1).\n")


# Section 3 – Broadcasting & Feature Scaling

print("=" * 70)
print("Section 3 – Broadcasting & Feature Scaling")
print("\n")

print("Broadcasting is NumPy's superpower: it lets us combine arrays of different shapes")
print("in a mathematically reasonable way, without writing loops.\n")

# Example: feature scaling for a tiny dataset
X = np.array([
    [1.0, 10.0, 100.0],
    [2.0, 20.0, 200.0],
    [3.0, 30.0, 300.0]
])
print("Original feature matrix X:\n", X, "\n")

feature_means = X.mean(axis=0)
feature_stds = X.std(axis=0)

print("Feature means:", feature_means)
print("Feature std devs:", feature_stds, "\n")

print("Now we Z-score each column: (X - mean) / std\n")
X_scaled = (X - feature_means) / feature_stds
print("Scaled feature matrix X_scaled:\n", X_scaled, "\n")

print("Notice: X is shape", X.shape, "and feature_means is shape", feature_means.shape)
print("NumPy 'stretches' feature_means and feature_stds across rows – that's broadcasting.")
print("Most ML models like features on similar scales, so this pattern is everywhere.\n")


# Section 4 – Boolean Masks & Filtering (selecting the right rows)

print("=" * 70)
print("Section 4 – Boolean Masks & Filtering (selecting the right rows)")
print("\n")

print("Boolean masks let us ask questions like:")
print("'Which students scored above 80?'")
print("and then pull out exactly those values.\n")

scores = np.array([72, 88, 95, 67, 81, 90])
print("Scores:", scores)

mask = scores >= 85
print("Mask (scores >= 85):", mask)

high_scorers = scores[mask]
print("High scorers:", high_scorers, "\n")

print("We can combine conditions with & (and), | (or), ~ (not).")
print("Example: scores between 70 and 90 (inclusive):")
mid_mask = (scores >= 70) & (scores <= 90)
print("Mask:", mid_mask)
print("Scores between 70 and 90:", scores[mid_mask], "\n")

print("In real ML code, we use masks to:")
print("  • Filter out bad rows")
print("  • Handle missing values")
print("  • Build clean training subsets\n")


# Section 5 – Linear Algebra & Dot Products (the math under the hood)

print("=" * 70)
print("Section 5 – Linear Algebra & Dot Products (the math under the hood)")
print("\n")

print("At the heart of many ML models is a simple operation: the dot product.")
print("This shows up in linear regression, logistic regression, and even deep nets.\n")

# Single prediction example: y = w · x + b
x = np.array([1.0, 2.0, 3.0])       # features
w = np.array([0.5, -1.0, 2.0])      # weights
b = 0.1                             # bias

print("Feature vector x:", x)
print("Weight vector  w:", w)
print("Bias term       b:", b, "\n")

dot_value = np.dot(w, x)
y = dot_value + b

print("Dot product w · x =", dot_value)
print("Prediction y = w · x + b =", y, "\n")

print("Now, batch version with a small matrix of samples:\n")

X_batch = np.array([
    [1.0, 2.0, 3.0],   # sample 1
    [0.0, 1.0, 1.0],   # sample 2
    [2.0, 0.0, 4.0]    # sample 3
])

print("Feature matrix X_batch:\n", X_batch)
print("Weight vector w:", w, "\n")

y_batch = X_batch @ w + b   # matrix-vector product + bias
print("Batch predictions y_batch = X_batch @ w + b:\n", y_batch, "\n")

print("The '@' operator is matrix multiplication.")

# Section 6 – Randomness & Reproducibility (making experiments repeatable)

print("=" * 70)
print("Section 6 – Randomness & Reproducibility (making experiments repeatable)")
print("\n")

print("ML relies heavily on random numbers (for splits, initialization, etc.).")
print("Reproducibility = being able to rerun code and get the same results.")
print("We control this with seeds.\n")

print("Setting a random seed:")
np.random.seed(42)

rand_nums = np.random.randn(5)
print("Random numbers from N(0,1):", rand_nums, "\n")

print("Simulating a tiny synthetic regression dataset:")
np.random.seed(123)  # fresh seed
n_samples = 5
X_syn = np.random.rand(n_samples, 1)  # one feature
noise = 0.1 * np.random.randn(n_samples, 1)
true_w = 2.5
true_b = 1.0
y_syn = true_w * X_syn + true_b + noise

print("Feature matrix X_syn:\n", X_syn)
print("Target values y_syn:\n", y_syn, "\n")