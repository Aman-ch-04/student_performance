import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1️⃣ Load Dataset
df = pd.read_csv("data/student.csv")

print("Dataset Loaded Successfully\n")

# 2️⃣ Display first rows
print("First 5 Rows:")
print(df.head())

# 3️⃣ Dataset information
print("\nDataset Info:")
print(df.info())

# 4️⃣ Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# 5️⃣ Average scores by gender
print("\nAverage Scores by Gender:")
print(df.groupby("gender")[["math_score", "reading_score", "writing_score"]].mean())

# 6️⃣ Histogram of Math Scores
plt.hist(df["math_score"])
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.show()

# 7️⃣ Scatter Plot: Reading vs Writing
plt.scatter(df["reading_score"], df["writing_score"])
plt.title("Reading vs Writing Scores")
plt.xlabel("Reading Score")
plt.ylabel("Writing Score")
plt.show()

# 8️⃣ Simple Linear Regression
X = df[["reading_score"]]
y = df["writing_score"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[70]])

print("\nPredicted writing score for reading score 70:", prediction)