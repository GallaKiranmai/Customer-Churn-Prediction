import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
# Current file location
current_dir = os.path.dirname(__file__)

# CSV path
csv_path = os.path.join(current_dir, "Dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Read dataset
df = pd.read_csv(csv_path)

print("Dataset Loaded Successfully!")
print(df.head())
# =====================================
# Feature Selection
# =====================================

df.drop("customerID", axis=1, inplace=True)


# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Column Names
print("\nColumn Names:")
print(df.columns)

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())
# Remove customerID column


print("\ncustomerID column removed successfully!")
print(df.head())
# Check Churn values
print("\nChurn Count:")
print(df["Churn"].value_counts())
# Churn Distribution Graph

plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()
# Monthly Charges vs Churn

plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.show()
# Tenure Distribution

plt.figure(figsize=(8,5))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30)

plt.title("Customer Tenure Distribution")

plt.show()
from sklearn.preprocessing import LabelEncoder

# Create Label Encoder
le = LabelEncoder()

# Convert all object columns into numbers
for column in df.columns:
    if df[column].dtype == "object":
        df[column] = le.fit_transform(df[column])

print("\nData Encoding Completed!")
print(df.head())
print(df.columns)
# =====================================
# Feature Selection
# =====================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)
# =====================================
# Train Test Split
# =====================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# =====================================
# Logistic Regression Model
# =====================================

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")
# =====================================
# Prediction
# =====================================

y_pred = model.predict(X_test)

print(y_pred[:10])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)
from sklearn.metrics import classification_report

print("\nClassification Report")

print(classification_report(y_test, y_pred))
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
plt.title("Confusion Matrix")
plt.show()