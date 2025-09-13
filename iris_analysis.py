# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------
try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # Add species names

    # Display first 5 rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Dataset info
    print("Dataset info:")
    print(df.info(), "\n")

    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # (No missing values in Iris dataset, but we’ll still handle it just in case)
    df = df.dropna()

except FileNotFoundError:
    print("Error: Dataset file not found. Please check the file path.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")


# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------
try:
    # Compute basic statistics
    print("Basic statistics:")
    print(df.describe(), "\n")

    # Group by species and compute mean of numerical columns
    group_means = df.groupby("species").mean(numeric_only=True)
    print("Mean values grouped by species:")
    print(group_means, "\n")

    # Interesting finding example
    print("Observation: Iris-virginica generally has the largest petal length and width.\n")

except Exception as e:
    print(f"Error during analysis: {e}")


# -------------------------------
# Task 3: Data Visualization
# -------------------------------
try:
    # Use seaborn style for nicer plots
    sns.set(style="whitegrid")

    # 1. Line Chart - simulate trend over index (since Iris has no time data)
    plt.figure(figsize=(8,5))
    plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
    plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="green")
    plt.title("Line Chart of Sepal vs Petal Length")
    plt.xlabel("Index")
    plt.ylabel("Length (cm)")
    plt.legend()
    plt.show()

    # 2. Bar Chart - average petal length by species
    plt.figure(figsize=(6,4))
    sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="Set2")
    plt.title("Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length (cm)")
    plt.show()

    # 3. Histogram - distribution of sepal width
    plt.figure(figsize=(6,4))
    plt.hist(df["sepal width (cm)"], bins=15, color="orange", edgecolor="black")
    plt.title("Histogram of Sepal Width")
    plt.xlabel("Sepal Width (cm)")
    plt.ylabel("Frequency")
    plt.show()

    # 4. Scatter Plot - sepal length vs petal length
    plt.figure(figsize=(6,4))
    sns.scatterplot(
        x="sepal length (cm)",
        y="petal length (cm)",
        hue="species",
        data=df,
        palette="Set1"
    )
    plt.title("Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend(title="Species")
    plt.show()

except Exception as e:
    print(f"Error during visualization: {e}")
