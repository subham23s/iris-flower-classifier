# 🌸 Iris Flower Classifier using KNN

Classifies iris flowers into 3 species (Setosa, Versicolor, Virginica) using K-Nearest Neighbors algorithm. Includes elbow method for optimal K selection, pair plots, feature distributions and confusion matrix. Built with Python and scikit-learn.

---

## 📊 Project Overview

This project uses the famous Iris dataset (150 flowers, 4 features, 3 classes) — built directly into sklearn, no download needed. It introduces the KNN algorithm, multi-class classification, and cross validation for finding the optimal K value.

---

## 🎯 Results

| K value | CV Accuracy |
|---------|------------|
| Best K (auto-selected) | ~97-98% |

---

## 🆕 What's New (vs previous projects)

| Concept | Explanation |
|---------|------------|
| KNN | No training phase — memorizes data, predicts by majority vote |
| Multi-class | 3 classes (Setosa, Versicolor, Virginica) not just 2 |
| Elbow Method | Cross validation to find best K (1-20 tested) |
| Pair Plot | Visualizes all feature combinations at once |
| predict_proba | Returns confidence % for each class |

---

## 🌸 Custom Predictions

```
Sepal 5.1×3.5, Petal 1.4×0.2  → SETOSA     (typical)
Sepal 6.0×2.7, Petal 5.1×1.6  → VERSICOLOR (typical)
Sepal 6.3×3.3, Petal 6.0×2.5  → VIRGINICA  (typical)
Sepal 5.5×2.5, Petal 4.0×1.3  → borderline case!
```

---

## 📁 Project Structure

```
iris-flower-classifier/
│
├── iris.py                    # Main script
├── requirements.txt           # Dependencies
├── pair_plot.png              # All feature combinations
├── feature_distributions.png  # Distributions by species
├── best_k_plot.png            # K vs accuracy curve
└── confusion_matrix.png       # Model evaluation
```

> No dataset download needed — Iris is built into scikit-learn!

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting |
| `seaborn` | Pair plots and visualizations |
| `scikit-learn` | KNN, StandardScaler, metrics |

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/subham23s/iris-flower-classifier.git
cd iris-flower-classifier
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the project**
```bash
python iris.py
```

No dataset download needed — loads automatically from scikit-learn!

---

## 🧠 What I Learned

- How KNN works — lazy learning with no training phase
- Why StandardScaler is critical for distance-based algorithms
- Finding optimal K using cross validation elbow method
- Multi-class classification with 3+ labels
- Using predict_proba for confidence scores

---

## 👨‍💻 Author

**Subham Mishra**
BTech 3rd Year | CSE (AI/ML)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/subhammishra23/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/subham23s)

---

## 📌 Day 8 of My Daily AI/ML Build Challenge

Check out my other projects on [GitHub](https://github.com/subham23s).