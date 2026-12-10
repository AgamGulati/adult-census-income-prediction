# Adult Census Income Prediction

A Machine Learning project that predicts whether an individual's annual income exceeds **$50K** using demographic and employment-related information from the Adult Census Income dataset.

The project explores data preprocessing, exploratory data analysis, classification algorithms, model evaluation, and deployment through a Streamlit web application.

## Project Overview

The objective is to build and compare multiple supervised machine learning models to classify individuals into two income categories:

- `<=50K` — Annual income is $50,000 or below.
- `>50K` — Annual income is above $50,000.

**Dataset:** [Adult Census Income Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult)

## Dataset and Preprocessing

- Original dataset: 32,561 records.
- Duplicate records identified and removed: 24.
- Final dataset: 32,537 records.
- Features: 14 input features.
- Target: Income category.

Missing values were identified in `workclass`, `occupation`, and `native-country`.

Preprocessing included:
- Median imputation for numerical features.
- Most-frequent-value imputation for categorical features.
- Standardization of numerical features using `StandardScaler`.
- One-hot encoding of categorical features.
- Stratified 80:20 train-test split.

## Machine Learning Models

Eight classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Linear Support Vector Machine (SVM)
6. Linear Discriminant Analysis (LDA)
7. K-Nearest Neighbors (KNN)
8. Gaussian Naive Bayes

## Model Performance

The models were evaluated using Accuracy, Precision, Recall, F1-score, and ROC-AUC.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 87.17% | 79.63% | 62.82% | 70.23% | 92.66% |
| Logistic Regression | 85.69% | 74.37% | 61.99% | 67.62% | 90.99% |
| Linear SVM | 85.73% | 75.26% | 60.71% | 67.21% | 90.96% |
| Random Forest | 86.28% | 79.95% | 57.46% | 66.86% | 91.65% |
| Decision Tree | 86.36% | 80.63% | 57.08% | 66.84% | 91.06% |
| LDA | 84.73% | 72.89% | 58.29% | 64.78% | 89.55% |
| KNN | 83.47% | 67.08% | 61.61% | 64.23% | 86.47% |
| Gaussian Naive Bayes | 53.61% | 33.69% | 95.60% | 49.83% | 74.92% |

**Best overall baseline model:** Gradient Boosting, with an accuracy of 87.17% and ROC-AUC of 92.66%.

## Streamlit Application

The project includes an interactive Streamlit application where users can enter demographic and employment-related information and receive an income prediction with class probabilities.

### Run the application locally

1. Clone this repository:

   ```bash
   git clone https://github.com/AgamGulati/adult-census-income-prediction.git
   cd adult-census-income-prediction
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Jupyter notebook to train the model and generate the required model artifact:

   `income_prediction_pipeline.pkl`

4. Ensure the generated artifact is in the same directory as `app.py`.

5. Launch the application:

   ```bash
   streamlit run app.py
   ```

## Repository Structure

```text
adult-census-income-prediction/
│
├── adult_income_analysis.ipynb
├── app.py
├── Annual_Income_Prediction_Project_Report.pdf
├── README.md
└── requirements.txt
```

## Team Members

| Name | Student ID |
|---|---|
| Agam Gulati | MT2026004 |
| Vinayak Vikram Singh | MT2026116 |
| Gayatri Mestry | MT2026027 |
| Harsh Saini | MT2026033 |

## Limitations and Ethical Considerations

The dataset contains demographic attributes that may reflect historical social and economic biases. Model predictions should therefore be interpreted carefully.

This project is intended strictly for educational and academic purposes. Predictions should not be used to make actual employment, financial, or other consequential decisions.

---

**Course:** AIT511 – Machine Learning  
**Institution:** International Institute of Information Technology Bangalore (IIIT-B)
