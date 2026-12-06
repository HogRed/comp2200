# simple_plotting_basics.py

# Package imports
import numpy as np
import matplotlib.pyplot as plt

# 1. LINE PLOTS
# Let's start with something simple: plotting a line.
# We'll make a sequence of x-values and compute a sine wave.

x = np.linspace(0, 10, 200)     # 200 points from 0 to 10
y = np.sin(x)                     # sine of each x-value

plt.figure(figsize=(8, 4))
plt.plot(x, y)  # default line plot
plt.title("Simple Line Plot: y = sin(x)")
plt.xlabel("x-values")
plt.ylabel("sin(x)")
plt.grid(True)  # always helpful for readability
plt.show()


# 2. SCATTER PLOTS
# Scatter plots are your go-to for visualizing data points.
# Let's simulate a noisy linear relationship.

np.random.seed(42) # for reproducibility

# 50 points from 0 to 10
x_points = np.linspace(0, 10, 50)

# y = 2x + 1 + noise (normal distribution; mean=0, std=3, number of points=50)
y_points = 2.0 * x_points + 1.0 + np.random.normal(scale=3.0, size=50)

plt.figure(figsize=(8, 4)) # scatter plot with a plot space of 8x4 inches
plt.scatter(x_points, y_points)
plt.title("Scatter Plot: Noisy Linear Relationship")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()


# 3. SUBPLOTS (MULTIPLE PLOTS IN ONE FIGURE)
# Subplots let you show different views side-by-side.
# This will be very helpful when you compare model performance metrics.

plt.figure(figsize=(10, 4)) # create a figure that is 10x4 inches

# Left subplot: sine
plt.subplot(1, 2, 1) # 1 row, 2 columns, first subplot
plt.plot(x, np.sin(x), color='blue')
plt.title("Sine Wave")
plt.xlabel("x")

# Right subplot: cosine
plt.subplot(1, 2, 2) # 1 row, 2 columns, second subplot
plt.plot(x, np.cos(x), color='red')
plt.title("Cosine Wave")
plt.xlabel("x")

plt.tight_layout()  # prevents overlap
plt.show()


# 4. LABELS, TITLES, AND LEGENDS
# Legends are used when multiple curves appear in one plot.

plt.figure(figsize=(8, 4))
plt.plot(x, np.sin(x), label="sin(x)") # sine curve
plt.plot(x, np.cos(x), label="cos(x)") # cosine curve
plt.title("Using a Legend with Multiple Curves")
plt.xlabel("x")
plt.ylabel("value")
plt.legend() # show legend
plt.grid(True)
plt.show()


# 5. SAVING FIGURES
# Matplotlib allows you to save figures directly to disk.
# This is useful when you need to include results in a report or project.

plt.figure(figsize=(6, 4))
plt.scatter(x_points, y_points, color='green')
plt.title("Saved Scatter Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)

# Save the figure (PNG is good for most uses)
plt.savefig("saved_scatter_plot.png", dpi=300)

# You can also save as PDF, SVG, JPG, etc.
# plt.savefig("plot.pdf")

plt.show()

# Confirmation message
print("Plot saved as 'saved_scatter_plot.png' in your current directory.")