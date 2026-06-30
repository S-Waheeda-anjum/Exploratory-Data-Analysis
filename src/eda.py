import pandas as pd

# Load dataset
df = pd.read_csv("dataset/titanic.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nDataset Info")
print(df.info())

print("\nSummary Statistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())
# Remove duplicates
df = df.drop_duplicates()

# Fill missing Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin (too many missing values)
df = df.drop(columns=["Cabin"])

# Save cleaned dataset
df.to_csv("dataset/cleaned_titanic.csv", index=False)

print("Cleaning completed successfully!")