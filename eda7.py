# ================================
# Breast Cancer Classification Project
# ================================

# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load Dataset
data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# 0 = Malignant, 1 = Benign
print(df.head())

# 3. Basic Info
print("\nDataset Shape:", df.shape)
print("\nClass Distribution:\n", df['target'].value_counts())

# 4. Train-Test Split
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Feature Scaling (VERY IMPORTANT 🔥)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Model - Random Forest
rf = RandomForestClassifier(random_state=42)

# 7. Hyperparameter Tuning (GridSearch 🔥)
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    verbose=2,
    scoring='accuracy'
)

grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)

# 8. Best Model
best_model = grid.best_estimator_

# 9. Predictions
y_pred = best_model.predict(X_test)

# 10. Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 11. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


importances = best_model.feature_importances_
features = pd.Series(importances, index=data.feature_names).sort_values(ascending=False)

plt.figure(figsize=(10,6))
features.head(10).plot(kind='bar')
plt.title("Top 10 Important Features")
plt.show()