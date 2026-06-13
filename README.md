# 💳 Credit Card Fraud Detection Using Machine Learning

A Machine Learning project that detects fraudulent credit card transactions using Logistic Regression. The project addresses the challenge of highly imbalanced financial transaction data by applying data balancing techniques and building a classification model to identify fraudulent activities.

---

## 📌 Project Overview

Credit card fraud is a significant issue in the financial industry, leading to substantial losses for businesses and customers. Detecting fraudulent transactions quickly and accurately is essential for maintaining financial security.

This project uses Logistic Regression to classify transactions as:

- Legitimate Transaction (Class = 0)
- Fraudulent Transaction (Class = 1)

The dataset is balanced using random sampling to improve model performance.

---

## 🎯 Objectives

- Analyze credit card transaction data.
- Handle highly imbalanced datasets.
- Build a fraud detection model.
- Train and evaluate a Logistic Regression classifier.
- Predict fraudulent transactions accurately.

---

## 📂 Dataset

Dataset File:

```text
credit_data.csv
```

### Features

The dataset contains:

- Transaction features (V1, V2, V3, ..., V28)
- Time
- Amount
- Class

### Target Variable

| Class | Meaning |
|---------|----------|
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn

---

## ⚙️ Machine Learning Workflow

### 1. Data Collection

Load transaction data using Pandas.

```python
credit_card_data = pd.read_csv('credit_data.csv')
```

---

### 2. Data Exploration

Performed:

- Dataset information analysis
- Missing value checking
- Class distribution analysis
- Statistical summaries

Examples:

```python
credit_card_data.info()
credit_card_data.isnull().sum()
credit_card_data['Class'].value_counts()
```

---

### 3. Handling Imbalanced Data

The original dataset contains:

- Large number of legitimate transactions
- Very small number of fraudulent transactions

To balance the dataset:

```python
legit_sample = legit.sample(n=492)
```

A random sample of legitimate transactions is combined with all fraud cases.

```python
new_dataset = pd.concat([legit_sample, fraud], axis=0)
```

This creates a balanced dataset for training.

---

### 4. Feature and Target Separation

Features:

```python
X = new_dataset.drop(columns='Class')
```

Target:

```python
Y = new_dataset['Class']
```

---

### 5. Train-Test Split

Dataset is divided into:

- Training Data: 80%
- Testing Data: 20%

```python
train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)
```

---

### 6. Model Training

Logistic Regression model:

```python
model = LogisticRegression()
```

Training:

```python
model.fit(X_train, Y_train)
```

---

### 7. Model Evaluation

Performance is evaluated using Accuracy Score.

```python
from sklearn.metrics import accuracy_score
```

Metrics:

- Training Accuracy
- Testing Accuracy

---

## 📊 Results

The model successfully classifies transactions as:

- Legitimate
- Fraudulent

Evaluation Metrics:

```text
Accuracy on Training Data
Accuracy on Test Data
```

Performance may vary depending on the train-test split and dataset version.

---

## 📁 Project Structure

```text
credit-card-fraud-detection/
│
├── credit_data.csv (with big size issue i paste dataset url https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
├── credit_card_fraud_detection.py
├── requirements.txt
├── README.md
```

---

## ▶️ Installation

### Clone Repository

```bash
git clone https://github.com/vatsal-dhuvad/credit-card-fraud-detection.git
```

### Navigate to Project Folder

```bash
cd credit-card-fraud-detection
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Project

```bash
python credit_card_fraud_detection.py
```

---

## 📊 Evaluation Metric

### Accuracy Score

```python
accuracy_score()
```

Used to evaluate:

- Training Performance
- Testing Performance

---

## 📈 Sample Output

```text
Accuracy on Training data : 0.95

Accuracy score on Test Data : 0.93
```

*(Results may vary depending on dataset and sampling.)*

---

## 🚀 Future Enhancements

- Random Forest Classifier
- XGBoost Classifier
- SMOTE Oversampling
- Precision, Recall & F1 Score Analysis
- ROC-AUC Evaluation
- Fraud Detection Dashboard
- Streamlit Web Application
- Real-Time Fraud Monitoring System

---

## 💼 Real-World Applications

- Banking Security Systems
- Credit Card Fraud Prevention
- Financial Risk Management
- Online Payment Fraud Detection
- FinTech Analytics
- Transaction Monitoring Systems

---

## 📚 Skills Demonstrated

- Data Analysis
- Data Balancing
- Classification Models
- Logistic Regression
- Fraud Detection
- Machine Learning
- Model Evaluation
- Predictive Analytics
- Financial Data Analysis

---

## 👨‍💻 Author

**Vatsal Dhuvad**

GitHub: https://github.com/vatsal-dhuvad

---

## ⭐ If you found this project useful, consider giving it a star on GitHub.
