import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# -----------------------------
# Load Data
# -----------------------------
dev_df = pd.read_csv("developer_stylometry.csv")
export_df = pd.read_csv("2025-10-04T05-30_export.csv")

print(" Loaded:", dev_df.shape, "rows")

# -----------------------------
# Encode labels
# -----------------------------
label_encoder = LabelEncoder()
dev_df["owner_encoded"] = label_encoder.fit_transform(dev_df["owner"])

# -----------------------------
# Prepare feature matrix
# -----------------------------
X = dev_df.drop(columns=["owner", "filename", "owner_encoded"], errors="ignore")
y = dev_df["owner_encoded"]

# Scale features (helps Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# -----------------------------
# Lightweight Model
# -----------------------------
print("\n Training Logistic Regression...")
model = LogisticRegression(max_iter=300, solver='lbfgs', multi_class='multinomial', n_jobs=-1)
model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
y_pred = model.predict(X_test)
print("\n Classification Report:")
print(classification_report(y_test, y_pred))
print("Overall Accuracy:", round(accuracy_score(y_test, y_pred), 4))

# -----------------------------
# Predict on sample CSV
# -----------------------------
sample = export_df.drop(columns=["Unnamed: 0"], errors="ignore")
sample = sample.reindex(columns=X.columns, fill_value=0)
sample_scaled = scaler.transform(sample)

preds = model.predict(sample_scaled)
owners = label_encoder.inverse_transform(preds)

print("\n Predictions for export file:")
for name, owner in zip(export_df["Unnamed: 0"], owners):
    print(f"  {name} -> Predicted owner: {owner}")

print("\n Done.")
