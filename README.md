Device Fault Detection: IEEE ML Challenge

**Team Information**

* **Team ID:** 48CB39
* **Team Name:** Team X
* **Members:** Ratnesh Kumar Pathak, Ankush Kumar
* **Institute:** Graphic Era Hill University

---

**Project Objective**

The goal of this project is to build an intelligent monitoring system that analyzes 47 quantitative features (F01–F47) from a device to detect operational faults. This is a binary classification task where:

**Class 0:** Normal Operation
**Class 1:** Faulty Condition

---

**Project Architecture**

We have organized the repository following professional software engineering standards:

* `data/`: Contains `TRAIN.csv` and `TEST.csv`.
* `notebooks/`: Exploratory Data Analysis experiments.
* `src/`: Core logic including `train.py` (model pipeline) and `eda_check.py` (data integrity).
* `submission/`: Final predicted results in `FINAL.csv`.
* `requirements.txt`: List of dependencies (pandas, scikit-learn, numpy, joblib).

---

**Implementation Workflow**

**1. Data Integrity Check (EDA)**

Before training, we executed `eda_check.py` to audit the dataset.

* **Integrity:** The dataset contained **0 missing values**, requiring no imputation.
* **Class Balance:** The distribution is approximately **60.45% Normal** and **39.55% Faulty**, providing a strong baseline for binary classification.
* **Scaling Requirement:** Features showed significant variance in ranges, necessitating a standardized scaling approach.

**2. The Machine Learning Pipeline**

We utilized a **Scikit-Learn Pipeline** to prevent data leakage and ensure consistent preprocessing.

* **Preprocessing:** `StandardScaler` was used to normalize the 47 features (mean=0, variance=1).
* **Model:** **HistGradientBoostingClassifier**. This was chosen for its histogram-based binning, which allows for high-speed training and excellent handling of non-linear numerical data.

**3. Validation Strategy**

To ensure the model generalizes to unseen hardware data, we used **5-Fold Cross-Validation**. This confirms that the model's accuracy is stable and not a result of overfitting to a specific data split.

---

**How to Replicate**

1. **Install Dependencies:**
```bash
pip install -r requirements.txt

```

2. **Run EDA Report:**
```bash
python src/eda_check.py

```

3. **Train and Predict:**
```bash
python src/train.py

```
