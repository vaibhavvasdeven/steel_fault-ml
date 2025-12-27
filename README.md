# 🏭 Steel Plate Fault Detection using Machine Learning

## 📌 Project Overview

This project focuses on **detecting faults in steel plates** using machine learning techniques.
The dataset contains **geometric, luminosity, and surface-related features** extracted from steel plates, along with multiple fault categories.

The goal is to:

* Perform **Exploratory Data Analysis (EDA)**
* Engineer a **binary fault detection target**
* Train and evaluate multiple **classification models**
* Identify the **best-performing model**
* Save the trained model for deployment

---

## 📂 Dataset Information

* **Source File:** `stell-faults.csv`
* **Total Samples:** 1,941
* **Total Features:** 34
* **Target Fault Types (7):**

  * Pastry
  * Z_Scratch
  * K_Scatch
  * Stains
  * Dirtiness
  * Bumps
  * Other_Faults

### 🔹 Binary Target Creation

A new target variable **`Faulty`** was created:

* `1` → At least one fault present
* `0` → No fault present

```python
df["Faulty"] = df[fault_columns].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)
```

---

## 🔍 Exploratory Data Analysis (EDA)

The following analyses were performed:

* Dataset structure and data types
* Class distribution visualization
* Statistical feature summary
* Correlation heatmap
* Boxplots for outlier detection
* Pairplots for feature relationships
* Density plots for feature distributions

---

## 🚨 Outlier Treatment

An **IQR-based outlier removal technique** was applied to numerical features:

* **Original Dataset Shape:** `(1941, 35)`
* **After Outlier Removal:** `(467, 35)`

This helped reduce noise and improve feature quality.

---

## 🧠 Machine Learning Models

Three classification models were trained and evaluated:

### 1️⃣ Logistic Regression (Baseline)

* **Accuracy:** ~93%
* Performs well on majority class but weaker recall for faulty plates

### 2️⃣ Decision Tree

* **Accuracy:** ~90%
* Interpretable but prone to ov

