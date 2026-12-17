# Telco Customer Churn Prediction

<a href="https://colab.research.google.com/github/pateldhruvkumar/Customer-Churn-Prediction/blob/main/Customer_Churn_Prediction.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Predicting which customers of a telecom company are likely to cancel their service, using the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.

## The problem

When a customer leaves, the company loses months of future revenue. If it can spot at-risk customers early, it can reach out with an offer before they go. A false alarm costs little (a phone call or a small discount), but a missed churner costs a lot. So the main goal was to catch as many churners as possible (recall), not just to get high accuracy.

## Dataset

- 7,043 customers, 21 columns
- Target: `Churn` (Yes/No). About 26.5% of customers churned
- 1,142 customers (about 16%) are senior citizens
- Features include contract type, tenure, monthly charges, internet service, payment method and add-on services

## Data cleaning

- `isna()` showed no missing values, but `TotalCharges` was stored as text and had blank entries for customers with tenure 0 who hadn't been billed yet. I converted it to numbers and filled those blanks with 0
- Converted Yes/No columns to 1/0: `Churn`, `Partner`, `Dependents`, `PaperlessBilling`, `PhoneService`, `MultipleLines` and the add-on service columns (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`)
- Treated "No internet service" and "No phone service" as 0, since the customer doesn't have that service either way
- Converted `gender` to 1/0 (Male = 1, Female = 0)
- One-hot encoded `Contract`, `PaymentMethod` and `InternetService`, dropping one column per feature to avoid redundancy
- Dropped `customerID`

## Approach

- 80/20 train/test split, stratified so both sets keep the same churn rate
- Baseline: a model that always predicts "no churn"
- Logistic regression (with scaling inside a pipeline, so the scaler only learns from training data) and random forest, both with balanced class weights to handle the imbalance
- Compared models on recall, precision, F1 and ROC-AUC

## Results

Test set: 1,409 customers, 374 of whom churned.

| Model | Accuracy | Recall (churn) | Precision (churn) | F1 (churn) | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | 0.73 | 0.00 | 0.00 | 0.00 | 0.500 |
| Logistic regression | 0.74 | 0.78 | 0.51 | 0.61 | 0.841 |
| Random forest | 0.79 | 0.48 | 0.64 | 0.55 | 0.827 |

The baseline gets 73% accuracy without catching a single churner, which shows why accuracy is misleading on this data.

Random forest had the highest accuracy, but logistic regression caught 78% of churners compared with 48%. That's about 290 customers caught instead of 180. Logistic regression raises more false alarms, but missing a churner costs more than an extra retention call, so **logistic regression is the better model for this problem**.

## Next steps

- Cross-validation to check the result holds beyond one train/test split
- Look at the logistic regression coefficients to see which features drive churn
- Tune the random forest to see if it can close the recall gap

## How to run

1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle link above
2. Open `Customer_Churn_Prediction.ipynb` in Google Colab (use the badge at the top)
3. The notebook reads the CSV from Google Drive. Upload the file to your Drive and change `file_path` in the loading cell to match where you saved it
4. Run all cells

## Tools

Python, pandas, scikit-learn, Google Colab
