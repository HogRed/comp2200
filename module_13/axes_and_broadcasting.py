# axes_and_broadcasting.py
# File to help build intuition about axes and
# how broadcasting works in NumPy
import numpy as np

print("=== 2D AXIS EXAMPLE ===")
A = np.array([[1, 2, 3], [4, 5, 6]])

print("A:")
print(A)
print("shape:", A.shape)

print("\nnp.sum(A, axis=0):")
print(np.sum(A, axis=0))
print("axis 0 disappears, so we keep one value per column")

print("\nnp.sum(A, axis=1):")
print(np.sum(A, axis=1))
print("axis 1 disappears, so we keep one value per row")


print("\n=== SIMPLE BROADCASTING EXAMPLE ===")
X = np.array([[1, 2], [3, 4], [5, 6]])

v = np.array([10, 20])

print("X:")
print(X)
print("shape:", X.shape)

print("\nv:")
print(v)
print("shape:", v.shape)

print("\nX - v:")
print(X - v)
print("shape:", (X - v).shape)

print(
    """
What happened?
- X has shape (3, 2)
- v has shape (2,)
- NumPy stretches v across all 3 rows
- So [10, 20] is subtracted from every row of X
"""
)


print("\n=== BROADCASTING FOR K-MEANS STYLE DISTANCES ===")
points = np.array([[1.0, 2.0], [4.0, 5.0], [8.0, 9.0]])  # shape (N, p) = (3, 2)

centroids = np.array([[1.0, 1.0], [5.0, 5.0]])  # shape (k, p) = (2, 2)

print("points:")
print(points)
print("shape:", points.shape)

print("\ncentroids:")
print(centroids)
print("shape:", centroids.shape)

diff = points[:, np.newaxis, :] - centroids[np.newaxis, :, :]

print("\ndiff = points[:, np.newaxis, :] - centroids[np.newaxis, :, :]")
print(diff)
print("shape:", diff.shape)

print(
    """
Interpretation of diff shape (3, 2, 2):
- axis 0 = which point
- axis 1 = which centroid
- axis 2 = which feature
"""
)

sq_diff = diff**2
dist_sq = np.sum(sq_diff, axis=2)

print("\nSquared differences:")
print(sq_diff)

print("\nnp.sum(sq_diff, axis=2):")
print(dist_sq)
print("shape:", dist_sq.shape)

print(
    """
Now axis 2 disappears:
- each point-centroid feature vector becomes one squared distance
- result shape is (N, k) = (3, 2)
- each row = one point
- each column = one centroid
"""
)
