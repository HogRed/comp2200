"""
COMP-2200: Introduction to Machine Learning
Homework: The Vector Space Matchmaker

You have been hired to write the core logic for a "Roommate Matcher" app.
Your program will decide which of three candidates is most similar to a
User, based on their living habits.

You will build a small ML pipeline:
    1. Data Stacking         -- organize all the vectors into one matrix
    2. Min-Max Scaling       -- squash every feature into the range [0, 1]
    3. Weighted Euclidean    -- measure distance, with user-chosen priorities

IMPORTANT: Use NumPy only. Do NOT use scikit-learn or SciPy for scaling or
distance -- write the math yourself.

Author: [YOUR NAME HERE]
Date:   [DATE]
"""

import numpy as np


# =============================================================================
# DATA (do not change)
# =============================================================================
# Features: [Cleanliness (1-10), Noise Tolerance (1-10), Monthly Budget ($)]

FEATURE_NAMES = ["Cleanliness", "Noise Tolerance", "Budget"]

user_raw = np.array([4, 3, 2400])

candidates_raw = {
    "Candidate A": np.array([9, 2, 2500]),
    "Candidate B": np.array([5, 5, 1200]),
    "Candidate C": np.array([2, 9, 600]),
}
candidate_names = list(candidates_raw.keys())


# =============================================================================
# PART 1: DATA CONSTRUCTION  (4 points)
# =============================================================================

def build_data_matrix(user, candidates):
    """
    Stack the User and all Candidates into a single matrix.

    Row 0 must be the User; rows 1, 2, 3 are the Candidates in order.

    Parameters
    ----------
    user : np.ndarray, shape (3,)
    candidates : dict of {name: np.ndarray of shape (3,)}

    Returns
    -------
    all_data : np.ndarray, shape (4, 3), dtype float
    """
    # YOUR CODE HERE
    # --------------
    # Hint: np.vstack takes a list of arrays and stacks them as rows.
    #       list(candidates.values()) gives you the candidate vectors.
    # Hint: Use .astype(float) so later division produces decimals.

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# TODO: Define the default weights -- equal importance for all 3 features.
# weights = ...


# =============================================================================
# PART 2: MIN-MAX SCALING  (6 points)
# =============================================================================

def min_max_scale(data):
    """
    Scale every column (feature) of `data` into the range [0, 1].

    Formula, applied column by column:
        scaled = (value - col_min) / (col_max - col_min)

    If a column has col_max == col_min (every value identical), the
    denominator is 0. Avoid crashing: replace a 0 denominator with 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_rows, n_features)

    Returns
    -------
    scaled : np.ndarray, same shape as data, every value in [0, 1]
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Minimum and maximum of each COLUMN
    # Hint: np.min(data, axis=0) works down the rows (one value per column)
    # col_min = ...
    # col_max = ...

    # Step 2: Denominator, with divide-by-zero protection
    # Hint: np.where(denom == 0, 1, denom)
    # denom = ...

    # Step 3: Apply the formula (NumPy broadcasts across all rows at once)
    # scaled = ...

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 3: WEIGHTED EUCLIDEAN DISTANCE  (6 points)
# =============================================================================

def calculate_weighted_dist(v1, v2, w):
    """
    Weighted Euclidean distance between two vectors.

        d(v1, v2) = sqrt( sum_i  w_i * (v1_i - v2_i)^2 )

    A bigger weight w_i makes differences in feature i count MORE.
    With w = [1, 1, 1] this is ordinary Euclidean distance.

    Parameters
    ----------
    v1, v2 : np.ndarray, shape (n_features,)  -- SCALED feature vectors
    w : np.ndarray, shape (n_features,)       -- non-negative weights

    Returns
    -------
    float
    """
    # YOUR CODE HERE
    # --------------

    # Step 1: Squared difference for each feature
    # squared_diffs = ...

    # Step 2: Multiply by the weights
    # weighted = ...

    # Step 3: Sum, then square root
    # return ...

    pass  # Remove this line

    # --------------
    # END YOUR CODE


# =============================================================================
# PART 4: THE MATCHMAKER LOOP  (4 points)
# =============================================================================

def find_best_match(user_scaled, candidates_scaled, w):
    """
    Compute the weighted distance from the User to every Candidate and
    return the closest one.

    Parameters
    ----------
    user_scaled : np.ndarray, shape (3,)
    candidates_scaled : dict of {name: scaled np.ndarray}
    w : np.ndarray, shape (3,)

    Returns
    -------
    best_name : str             -- name of the closest candidate
    distances : dict            -- {name: distance} for every candidate
    """
    distances = {}
    best_name = None
    min_dist = float("inf")

    # YOUR CODE HERE
    # --------------
    # Loop over candidates_scaled.items(). For each candidate:
    #   1. Compute the weighted distance to the user (Part 3)
    #   2. Store it in `distances`
    #   3. If it's the smallest so far, update min_dist and best_name

    # --------------
    # END YOUR CODE

    return best_name, distances


def print_results(label, w, best_name, distances):
    """Pretty-print one matchmaking run (provided -- do not modify)."""
    print(f"\n--- {label}: weights = {w.tolist()} ---")
    for name, d in distances.items():
        marker = "  <-- best match" if name == best_name else ""
        print(f"  Distance to {name}: {d:.4f}{marker}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("COMP-2200: The Vector Space Matchmaker")
    print("=" * 60)

    np.set_printoptions(precision=4, suppress=True)

    # Part 1
    all_data = build_data_matrix(user_raw, candidates_raw)
    print("\n[1] Raw data (row 0 = User):")
    print(all_data)

    # Part 2
    scaled_data = min_max_scale(all_data)
    print("\n[2] Scaled data (every value should be between 0 and 1):")
    print(scaled_data)

    user_scaled = scaled_data[0]
    candidates_scaled = {name: scaled_data[i + 1]
                         for i, name in enumerate(candidate_names)}

    # Parts 3 & 4: run the matchmaker under three different priorities
    scenarios = [
        ("Scenario 1 (equal priorities)", weights),   # from Part 1
        ("Scenario 2 (cleanliness matters most)", np.array([3.0, 1.0, 0.5])),
        ("Scenario 3 (budget matters most)", np.array([1.0, 1.0, 3.0])),
    ]
    print("\n[3] Matchmaking results:")
    for label, w in scenarios:
        best_name, distances = find_best_match(user_scaled, candidates_scaled, w)
        print_results(label, w, best_name, distances)

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()


# =============================================================================
# PART 4 ANALYSIS -- answer in comments below (part of the 4 points)
# =============================================================================
#
# Q1. With equal weights [1, 1, 1], who is the best match? Was it close?
#     Your answer:
#
#
# Q2. With weights [3, 1, 0.5], does the winner change? Explain WHY, using
#     the scaled values of each feature.
#     Your answer:
#
#
# Q3. With weights [1, 1, 3], does the winner change? Explain WHY.
#     Your answer:
#
#
# Q4. What would happen to the distances if you SKIPPED min-max scaling and
#     used the raw vectors? Which feature would decide the winner?
#     Your answer:
#
