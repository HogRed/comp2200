# train_test_split_manual.py

# Package imports
import numpy as np

# CREATE A SIMPLE TOY DATASET
# We'll pretend X contains our features and y contains our labels.
# For example, this might represent a (very fake) sports analytics dataset:
# X: [minutes_played, attempts]
# y: [points_scored]

np.random.seed(0)  # for reproducibility

num_samples = 20 # total number of samples

# Generate random features; 20 random integers between 10 and 40 for minutes played
# and between 5 and 20 for attempts
# FYI, upper bound in randint is exclusive, so randint(10, 40) gives values from 10 to 39.
minutes_played = np.random.randint(10, 40, size=num_samples)
attempts = np.random.randint(5, 20, size=num_samples)

# Let's create a "target" that's vaguely related to minutes and attempts
# adding random noise from normal distribution with mean 0 and stddev 5
points_scored = 0.5 * minutes_played + 1.5 * attempts + np.random.normal(
    loc=0.0, scale=5.0, size=num_samples
)

# Stack the features into a single matrix X of shape (num_samples, num_features)
X = np.column_stack((minutes_played, attempts))
y = points_scored

print("Shape of X:", X.shape)  # (20, 2)
print("Shape of y:", y.shape)  # (20,)
print("\nFirst few rows of X:\n", X[:5])
print("\nFirst few values of y:\n", y[:5])


# SET TRAIN/TEST SPLIT RATIO
# A very common choice is 80% train, 20% test.
# We'll compute how many samples belong in each split.

train_ratio = 0.8
test_ratio = 0.2  # this is just 1 - train_ratio, but we'll be explicit

num_train = int(num_samples * train_ratio) # 16 samples for training
num_test = num_samples - num_train # 4 samples for testing

print("\nNumber of training samples:", num_train)
print("Number of test samples:", num_test)


# 3. CREATE A RANDOM PERMUTATION OF INDICES
# This is the "shuffling" step.
# We don't want to just take the first 80% of the data because
# sometimes datasets have structure in their ordering (e.g., time).
# Randomly permuting the indices helps break any accidental patterns.

indices = np.arange(num_samples)  # [0, 1, 2, ..., 19]
print("\nOriginal indices:\n", indices)

np.random.shuffle(indices)
print("\nShuffled indices:\n", indices)


# USE THE SHUFFLED INDICES TO CREATE TRAIN/TEST SPLITS
# The first `num_train` indices go to the training set,
# and the remaining indices go to the test set.

train_indices = indices[:num_train]
test_indices = indices[num_train:]

print("\nTrain indices:\n", train_indices)
print()
print("Test indices:\n", test_indices)

# Use fancy indexing to select the rows from X and y
X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]

print("\nX_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# CHECK THAT WE DIDN'T LOSE OR DUPLICATE ANY SAMPLES
# This is a good habit: sanity checks.
# We should have:
# - No overlapping indices between train and test
# - Together they should cover all original indices

# Check for overlap
intersection = np.intersect1d(train_indices, test_indices)
print("\nOverlap between train and test indices (should be empty):", intersection)

# Check that all original indices are covered
all_indices_combined = np.sort(np.concatenate((train_indices, test_indices)))
print("\nAll indices combined and sorted:\n", all_indices_combined)

print()

print("Matches original indices?",
      np.array_equal(all_indices_combined, np.arange(num_samples)))


# PRINT A SMALL SAMPLE TO SEE THE SPLIT
print("\n--- SAMPLE OF TRAINING DATA ---")

for i in range(3):
    print(f"X_train[{i}] = {X_train[i]}, y_train[{i}] = {y_train[i]:.2f}")

print("\n--- SAMPLE OF TEST DATA ---")
for i in range(3):
    print(f"X_test[{i}] = {X_test[i]}, y_test[{i}] = {y_test[i]:.2f}")


# CREATE A FUNCTION FOR REUSABILITY / TO ENCAPSULATE LOGIC
def train_test_split(X, y, train_ratio=0.8, random_seed=None):
    # Set random seed for reproducibility
    if random_seed is not None:
        np.random.seed(random_seed)

    num_samples = X.shape[0] # total number of samples
    num_train = int(num_samples * train_ratio) # number of training samples
    
    indices = np.arange(num_samples) # original indices
    np.random.shuffle(indices) # shuffle indices
    
    train_indices = indices[:num_train] # first num_train indices for training
    test_indices = indices[num_train:] # remaining for testing
    
    # fancy indexing to create splits
    X_train = X[train_indices]
    y_train = y[train_indices]
    
    X_test = X[test_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test

# TEST THE FUNCTION
X_train_func, X_test_func, y_train_func, y_test_func = train_test_split(X, y, train_ratio=0.8, random_seed=42)
print("\nFunction-based split:")
print("X_train_func shape:", X_train_func.shape)
print("y_train_func shape:", y_train_func.shape)
print("X_test_func shape:", X_test_func.shape)
print("y_test_func shape:", y_test_func.shape)

# VERIFY THAT THE FUNCTION PRODUCES THE SAME RESULTS WHEN USING THE SAME SEED
X_train_func2, X_test_func2, y_train_func2, y_test_func2 = train_test_split(X, y, train_ratio=0.8, random_seed=42)
print("\nFunction produces consistent results with same seed?", 
      np.array_equal(X_train_func, X_train_func2) and
      np.array_equal(y_train_func, y_train_func2) and
      np.array_equal(X_test_func, X_test_func2) and
      np.array_equal(y_test_func, y_test_func2))

print()

# Example output:
print('X_train_func[0]:', X_train_func[0])
print('y_train_func[0]:', y_train_func[0])
print('X_test_func[0]:', X_test_func[0])
print('y_test_func[0]:', y_test_func[0])