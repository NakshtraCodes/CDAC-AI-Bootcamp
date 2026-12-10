import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sns.set_style("whitegrid")

# Task 1: Load the dataset
df = sns.load_dataset("titanic")

print("First five rows:")
print(df.head())


# Task 2: Handle missing values
print("\nMissing values:")
print(df.isnull().sum())

missing = df.isnull().mean() * 100
drop_cols = missing[missing > 50].index
df = df.drop(columns=drop_cols)

print("\nColumns dropped:", list(drop_cols))

num_cols = df.select_dtypes(include="number").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

cat_cols = df.select_dtypes(exclude="number").columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values left:", df.isnull().sum().sum())


# Task 3: Remove duplicate rows
duplicates = df.duplicated().sum()
print("\nDuplicate rows:", duplicates)

df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

clean = df.copy()


# Task 4: Convert categorical values into numbers
df_encoded = df.drop(columns=["alive", "embarked"])

bool_cols = df_encoded.select_dtypes(include="bool").columns
df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

cat_cols = df_encoded.select_dtypes(exclude=["number", "bool"]).columns
df_encoded = pd.get_dummies(
    df_encoded, columns=cat_cols, drop_first=True, dtype=int
)

print("\nEncoded data:")
print(df_encoded.head())


# Task 5: Feature scaling
scale_cols = ["age", "fare"]

minmax_data = pd.DataFrame(
    MinMaxScaler().fit_transform(df_encoded[scale_cols]),
    columns=scale_cols
)

standard_data = pd.DataFrame(
    StandardScaler().fit_transform(df_encoded[scale_cols]),
    columns=scale_cols
)

print("\nMin-Max scaling:")
print(minmax_data.describe().round(3))

print("\nStandard scaling:")
print(standard_data.describe().round(3))


# Task 6: Detect and handle outliers using IQR
outlier_mask = pd.DataFrame(index=df_encoded.index)

for col in scale_cols:
    q1 = df_encoded[col].quantile(0.25)
    q3 = df_encoded[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (df_encoded[col] < lower) | (df_encoded[col] > upper)
    outlier_mask[col] = outliers

    print(
        f"\n{col}: Q1={q1:.2f}, Q3={q3:.2f}, "
        f"IQR={iqr:.2f}, outliers={outliers.sum()}"
    )

    median = df_encoded.loc[~outliers, col].median()
    df_encoded.loc[outliers, col] = median

df_encoded.to_csv("cleaned_titanic.csv", index=False)
print("\nCleaned dataset saved.")
print("Final shape:", df_encoded.shape)


# Task 7: Data visualization
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, col in zip(axes, ["age", "fare"]):
    sns.histplot(clean[col], bins=30, kde=True, ax=ax)
    ax.set_title(col.title())

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, col in zip(axes, ["sex", "class", "embark_town"]):
    sns.countplot(x=col, data=clean, ax=ax)
    ax.set_title(col.title())

plt.tight_layout()
plt.show()


# Task 8: Survival analysis
plt.figure(figsize=(5, 4))
sns.countplot(x="survived", data=clean)
plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.title("Survival Count")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, col in zip(axes, ["sex", "class", "embark_town"]):
    if col == "sex":
        sns.barplot(x=col, y="survived", data=clean, errorbar=None, ax=ax)
    else:
        sns.barplot(
            x=col, y="survived", hue="sex",
            data=clean, errorbar=None, ax=ax
        )

    ax.set_title("Survival by " + col)
    ax.set_ylabel("Survival rate")

plt.tight_layout()
plt.show()


# Task 9: Correlation heatmap
corr = clean.select_dtypes(include="number").corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# Task 10: Boxplots and outliers
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, col in zip(axes, scale_cols):
    sns.boxplot(
        x="survived", y=col, data=clean,
        showfliers=False, ax=ax
    )
    sns.stripplot(
        x="survived", y=col, data=clean[outlier_mask[col]],
        color="red", size=4, ax=ax
    )
    ax.set_title(col.title() + " by Survival")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Not Survived", "Survived"])

plt.tight_layout()
plt.show()


# Task 11: Pair plot
sns.pairplot(
    clean[["age", "fare", "pclass", "survived"]],
    hue="survived"
)
plt.show()
