# ===== IMPORTS =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                              classification_report,
                              confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# =============================================================
# STEP 1 — LOAD AND EXPLORE DATA
# =============================================================


iris = load_iris()

# Convert to DataFrame for easier handling
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map(
    {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
)

print("\n📊 Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nFeature names:", iris.feature_names)
print("Classes      :", iris.target_names)
print("\nBasic statistics:")
print(df.describe())
print("\nClass distribution:")
print(df['species_name'].value_counts())
print("\nMissing values:", df.isnull().sum().sum())


# =============================================================
# STEP 2 — EDA VISUALIZATIONS
# =============================================================

# Plot 1: Pair plot — shows all feature combinations
plt.figure(figsize=(10, 8))
sns.pairplot(df, hue='species_name',
             vars=iris.feature_names,
             palette={'Setosa': '#5DCAA5',
                      'Versicolor': '#7F77DD',
                      'Virginica': '#F0997B'})
plt.suptitle('Iris Dataset — Pair Plot', y=1.02, fontsize=14)
plt.savefig('pair_plot.png', bbox_inches='tight')
plt.show()
print("\n✅ Pair plot saved!")

# Plot 2: Feature distributions by species
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

colors = {'Setosa': '#5DCAA5',
          'Versicolor': '#7F77DD',
          'Virginica': '#F0997B'}

for i, feature in enumerate(iris.feature_names):
    for species, color in colors.items():
        subset = df[df['species_name'] == species][feature]
        axes[i].hist(subset, alpha=0.7, label=species,
                     color=color, bins=15)
    axes[i].set_title(feature)
    axes[i].legend()

plt.suptitle('Feature Distributions by Species', fontsize=14)
plt.tight_layout()
plt.savefig('feature_distributions.png')
plt.show()
print("✅ Feature distributions saved!")


# =============================================================
# STEP 3 — PREPARE DATA
# =============================================================

X = df[iris.feature_names]
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# CRITICAL: Scale features for KNN!
# KNN uses distance — unscaled features give wrong distances
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("✅ Features scaled!")


# =============================================================
# STEP 4 — FIND BEST K (Elbow Method)
# =============================================================
# Test different K values and find which gives best accuracy
# Similar to Elbow Method in K-Means but for KNN!

print("\n🔍 Finding best K using cross validation...")

k_range  = range(1, 21)
cv_scores = []

for k in k_range:
    knn    = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled,
                             y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())
    print(f"   K={k:2d}: {scores.mean()*100:.2f}%")

best_k = k_range[cv_scores.index(max(cv_scores))]
print(f"\n✅ Best K: {best_k} (accuracy: {max(cv_scores)*100:.2f}%)")

# Plot K vs Accuracy
plt.figure(figsize=(8, 4))
plt.plot(k_range, [s*100 for s in cv_scores],
         'bo-', linewidth=2, markersize=8)
plt.axvline(x=best_k, color='red', linestyle='--',
            label=f'Best K={best_k}')
plt.title('KNN — Finding Best K')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Cross Validation Accuracy (%)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('best_k_plot.png')
plt.show()
print("✅ Best K plot saved!")


# =============================================================
# STEP 5 — TRAIN FINAL KNN MODEL
# =============================================================

print(f"\n🌸 Training KNN with K={best_k}...")
knn_final = KNeighborsClassifier(n_neighbors=best_k,
                                  metric='euclidean')
knn_final.fit(X_train_scaled, y_train)

y_pred   = knn_final.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Test Accuracy: {accuracy*100:.2f}%")


# =============================================================
# STEP 6 — DETAILED EVALUATION
# =============================================================

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=iris.target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title(f'Confusion Matrix — KNN K={best_k}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("✅ Confusion matrix saved!")


# =============================================================
# STEP 7 — COMPARE DIFFERENT K VALUES
# =============================================================

print("\n📊 Model Comparison (different K values):")
print(f"{'K':<8} {'CV Accuracy':<15} {'Notes'}")
print("-" * 40)

for i, (k, score) in enumerate(zip(k_range, cv_scores)):
    note = "← Best!" if k == best_k else ""
    print(f"K={k:<6} {score*100:.2f}%         {note}")


# =============================================================
# STEP 8 — PREDICT ON NEW FLOWERS
# =============================================================

def predict_flower(sepal_length, sepal_width,
                   petal_length, petal_width):
    flower = np.array([[sepal_length, sepal_width,
                        petal_length, petal_width]])
    flower_scaled = scaler.transform(flower)
    prediction    = knn_final.predict(flower_scaled)[0]
    probabilities = knn_final.predict_proba(flower_scaled)[0]
    species       = iris.target_names[prediction]

    print(f"\n🌸 New Flower:")
    print(f"   Sepal: {sepal_length}cm × {sepal_width}cm")
    print(f"   Petal: {petal_length}cm × {petal_width}cm")
    print(f"   Prediction: {species.upper()}")
    print(f"   Confidence:")
    for name, prob in zip(iris.target_names, probabilities):
        bar = '█' * int(prob * 20)
        print(f"   {name:<12}: {bar} {prob*100:.1f}%")

# Test with different flower measurements
predict_flower(5.1, 3.5, 1.4, 0.2)   # typical Setosa
predict_flower(6.0, 2.7, 5.1, 1.6)   # typical Versicolor
predict_flower(6.3, 3.3, 6.0, 2.5)   # typical Virginica
predict_flower(5.5, 2.5, 4.0, 1.3)   # borderline case!

print("\n🎉 Project Complete!")