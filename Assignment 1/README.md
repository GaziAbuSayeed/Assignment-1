# Disease Prediction using Machine Learning: Breast Cancer Diagnosis

This project predicts whether a breast tumour is **malignant** or **benign** from measurements of cell nuclei. It compares five machine learning models and reports Accuracy, Precision, Recall, F1-score and several other metrics.

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**, loaded directly from scikit-learn (`sklearn.datasets.load_breast_cancer`). The original source is the UCI Machine Learning Repository.

| Item | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric (mean, standard error and "worst" value of 10 nucleus measurements, such as radius, texture, concavity) |
| Target | Malignant (212, 37.3%) or Benign (357, 62.7%) |
| Missing values | 0 |
| Duplicate rows | 0 |

scikit-learn labels malignant as 0 and benign as 1. The notebook **flips this so that 1 = malignant (the disease)**. That way Precision and Recall describe how well the model finds cancer.

## Repository structure

```
.
├── disease_prediction.ipynb   # full, commented notebook with outputs
├── README.md
├── requirements.txt
└── results/                   # all plots and tables
    ├── 01_class_distribution.png
    ├── 02_feature_distributions.png
    ├── 03_correlation_heatmap.png
    ├── 04_target_correlation.png
    ├── 05_model_comparison.png
    ├── 06_confusion_matrices.png
    ├── 07_roc_pr_curves.png
    ├── 08_permutation_importance.png
    ├── 09_random_forest_importance.png
    ├── model_comparison.csv
    ├── cross_validation_results.csv
    └── best_hyperparameters.csv
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook disease_prediction.ipynb     # then Kernel -> Restart & Run All
```

No download is needed. The data comes with scikit-learn. The run takes under a minute. The random seed is fixed (42), so results are reproducible.

## Preprocessing (Phase A)

1. **Quality checks:** no missing values and no duplicates were found.
2. **Class balance:** 37.3% malignant, which is moderately imbalanced. The metrics focus on Recall and F1 of the malignant class, not only Accuracy.
3. **Exploration:** feature distributions by class, a correlation heatmap, and the correlation of each feature with the target. 21 feature pairs have |r| > 0.9 (radius, perimeter and area move together), so there is strong multicollinearity.
4. **Outliers:** counted with the IQR rule but **kept**. Large tumours are real, informative cases, not errors.
5. **Split:** stratified 80% train (455) and 20% test (114). The test set is used only for the final evaluation.
6. **Scaling:** `StandardScaler` inside a scikit-learn `Pipeline`, so it is fitted only on training data (also inside each cross-validation fold). This avoids data leakage.

## Models (Phase B)

| Model | Tuned hyperparameters | Best values |
|---|---|---|
| Logistic Regression | C | C = 1 |
| SVM (RBF kernel) | C, gamma | C = 10, gamma = scale |
| K-Nearest Neighbours | number of neighbours, weighting | 3 neighbours, uniform |
| Random Forest | trees, max depth, min samples per leaf | 200 trees, no depth limit, leaf = 1 |
| Gradient Boosting | trees, learning rate, max depth | 200 trees, rate 0.1, depth 2 |

Each model was tuned with `GridSearchCV` (5-fold stratified cross-validation, scored on the F1 of the malignant class) on the training set only.

## Results (Phase C)

### Test set (114 samples: 72 benign, 42 malignant)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Missed cancers (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|
| **SVM (RBF)** | **0.974** | **1.000** | **0.929** | **0.963** | 0.993 | 3 | 0 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | **0.996** | 3 | 1 |
| Random Forest | 0.965 | 1.000 | 0.905 | 0.950 | 0.994 | 4 | 0 |
| Gradient Boosting | 0.965 | 1.000 | 0.905 | 0.950 | 0.993 | 4 | 0 |
| KNN | 0.939 | 0.973 | 0.857 | 0.911 | 0.982 | 6 | 1 |

Specificity, PR-AUC and MCC are also in `results/model_comparison.csv`.

### 5-fold cross-validation on the training set (mean ± std)

| Model | Accuracy | Recall | F1-score |
|---|---|---|---|
| Logistic Regression | 0.974 ± 0.015 | 0.953 ± 0.040 | 0.964 ± 0.021 |
| SVM (RBF) | 0.976 ± 0.008 | 0.965 ± 0.029 | 0.967 ± 0.011 |
| KNN | 0.974 ± 0.018 | 0.935 ± 0.039 | 0.963 ± 0.025 |
| Random Forest | 0.963 ± 0.015 | 0.935 ± 0.039 | 0.949 ± 0.021 |
| Gradient Boosting | 0.974 ± 0.009 | 0.959 ± 0.014 | 0.965 ± 0.012 |

### Figures

All plots are in `results/`: class balance, feature distributions, correlations, the model comparison bar chart, confusion matrices, ROC and precision-recall curves, and feature importance.

## Discussion

- **Best model:** the SVM has the best test F1 (0.963) and also the best cross-validated F1 (0.967). Its test Precision is 1.0, so it raised no false alarms.
- **The models are close.** The top four are within about 1 point of F1. With only 42 malignant test cases, one patient changes Recall by about 2.4 points, so the gaps between SVM, Logistic Regression, Random Forest and Gradient Boosting are **not statistically meaningful**. Only KNN is clearly behind.
- **Simple models do well.** Logistic Regression is almost as good as the complex models and has the highest ROC-AUC (0.996). The classes are close to linearly separable.
- **The medical risk is missed cancers.** Every model missed 3 to 6 malignant tumours (false negatives), and false alarms were rare (0 to 1). In a real screening setting a false negative is the costlier error, so the decision threshold could be lowered to trade some Precision for higher Recall.
- **Important features:** the most important features for the SVM were *worst texture*, *worst concavity* and *mean concavity*. The Random Forest ranks size and shape features at the top (worst perimeter, worst area, worst concave points).

## Limitations

- The dataset is small (569 samples) and comes from one source, so these scores may not carry over to other hospitals or imaging equipment.
- The features come from already-digitised cell images, not raw images or patient records.
- The test set has only 114 samples, so the metrics are uncertain by a few points.
- This is a learning project, not a medical device. It must not be used for real diagnosis.

## References

- Street, W. N., Wolberg, W. H. and Mangasarian, O. L. (1993). *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE Symposium on Electronic Imaging.
- Dua, D. and Graff, C. *UCI Machine Learning Repository*, Breast Cancer Wisconsin (Diagnostic) data set.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
