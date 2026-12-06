## basics of numpy array manipulation
import numpy as np

# Create a 1D numpy array
array_1d = np.array([10, 20, 30, 40, 50])
print("Original 1D array:", array_1d)

# Access elements
print("First element:", array_1d[0])
print("Last element:", array_1d[-1])

# Slicing
print("Elements from index 1 to 3:", array_1d[1:4])
print("Every second element:", array_1d[::2])

# Modify elements
array_1d[2] = 99
print("Modified 1D array:", array_1d)

# Create a 2D numpy array
array_2d = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("\nOriginal 2D array:\n", array_2d)

# Access elements
print("Element at (0,1):", array_2d[0, 1])
print("Second row:", array_2d[1, :])
print("Third column:", array_2d[:, 2])

# Slicing
print("Sub-array (first two rows and first two columns):\n", array_2d[0:2, 0:2])

# Modify elements
array_2d[1, 1] = 99
print("Modified 2D array:\n", array_2d)

# Create a 3D numpy array
array_3d = np.array([[[1, 2],
                      [3, 4]],
                     [[5, 6], 
                      [7, 8]]])

print("\nOriginal 3D array:\n", array_3d)

# Access elements
print("Element at (1,0,1):", array_3d[1, 0, 1])
print("First 2D slice:\n", array_3d[0, :, :])
print("Second row of first 2D slice:", array_3d[0, 1, :])

# Slicing
print("Sub-array (all 2D slices, first row, all columns):\n", array_3d[:, 0, :])

# Modify elements
array_3d[0, 1, 1] = 99
print("Modified 3D array:\n", array_3d)

# Reshaping arrays
reshaped_array = array_1d.reshape((5, 1))
print("\nReshaped 1D array to 2D:\n", reshaped_array)

# Flattening arrays
flattened_array = array_2d.flatten()
print("Flattened 2D array to 1D:", flattened_array)

# Transposing arrays
transposed_array = array_2d.T
print("Transposed 2D array:\n", transposed_array)

# Combining arrays
array_a = np.array([1, 2, 3])
array_b = np.array([4, 5, 6])
combined_array = np.concatenate((array_a, array_b))
print("Combined 1D arrays:", combined_array)

# Stacking arrays
stacked_array = np.vstack((array_a, array_b))
print("Stacked 1D arrays into 2D array:\n", stacked_array)

# Splitting arrays
split_arrays = np.array_split(array_1d, 3)
print("Split 1D array into 3 parts:", split_arrays)
print('Shape of first split part:', split_arrays[0].shape)

# Copying arrays
copied_array = np.copy(array_2d)
copied_array[0, 0] = 99
print("\nOriginal 2D array after copying and modifying the copy:\n", array_2d)
print("Copied and modified array:\n", copied_array)

# View vs Copy
view_array = array_2d.view()
view_array[0, 1] = 88
print("\nOriginal 2D array after modifying the view:\n", array_2d)
print("View of the original array:\n", view_array)
# Note: Modifying the view affects the original array, while modifying the copy does not.

# Array properties
print("\nArray properties:")
print("Shape of 2D array:", array_2d.shape)
print("Data type of 2D array:", array_2d.dtype)
print("Number of dimensions of 3D array:", array_3d.ndim)
print("Size of 1D array:", array_1d.size)
print("Item size of 2D array (in bytes):", array_2d.itemsize)
print("Total bytes of 2D array:", array_2d.nbytes)

# Iterating over arrays
print("\nIterating over 2D array:")
for row in array_2d:
    print("Row:", row)

print("\nIterating over elements in 1D array:")
for element in array_1d:
    print("Element:", element)

print("\nIterating over elements in 2D array using nditer:")
for element in np.nditer(array_2d):
    print("Element:", element)

# Broadcasting example
array_c = np.array([[1, 2, 3], [4, 5, 6]])
array_d = np.array([10, 20, 30])
broadcasted_sum = array_c + array_d
print("\nBroadcasted sum of 2D and 1D arrays:\n", broadcasted_sum)
# Note: Broadcasting allows numpy to perform operations on arrays of different shapes in a way that makes sense mathematically.

# Boolean indexing
bool_index = array_1d > 25
print("\nBoolean indexing (elements greater than 25):", array_1d[bool_index])
print("Elements greater than 25 directly:", array_1d[array_1d > 25])

# Fancy indexing
indices = [0, 2, 4]
fancy_indexed_array = array_1d[indices]
print("Fancy indexed elements (indices 0, 2, 4):", fancy_indexed_array)
# Note: Fancy indexing allows you to access multiple array elements at once using an array of indices.