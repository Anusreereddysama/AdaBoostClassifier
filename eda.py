import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder
os.makedirs("images", exist_ok=True)

# Load dataset
df = pd.read_csv("data/raw/iris.csv")

# Display dataset
print(df.head())

# Dataset info
print(df.info())

# Missing values
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# Correlation heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.savefig("images/heatmap.png")

# Pairplot
pairplot = sns.pairplot(df, hue="Species")

pairplot.savefig("images/pairplot.png")

# Save processed dataset
df.to_csv(
    "data/processed/cleaned_iris.csv",
    index=False
)

print("Processed dataset saved successfully!")