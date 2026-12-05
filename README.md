# DeepCSAT: E-Commerce Customer Satisfaction Prediction

A reproducible ANN project for predicting the 1–5 CSAT score in the supplied Shopzilla support-interaction data. It covers integrity checks, feature engineering, model training, imbalance-aware evaluation, interpretation, and a portable prediction bundle.

The four deliverables mirror the file count in the linked reference repository, with a separate Colab-ready prediction notebook. The CSV is copied from the user-provided attachment. The reference is used for structure and topic context; the methodology follows the project brief and the observed data.

## Repository contents

1. **eCommerce_Customer_support_data.csv** — supplied source data.
2. **DeepCSAT_E_Commerce_Customer_Satisfaction_Score_Prediction.ipynb** — cleaning, EDA, feature engineering, ANN, evaluation, interpretation, and model-bundle export.
3. **DeepCSAT_Customer_Satisfaction_Prediction_Colab.ipynb** — separate local/Colab prediction workflow.
4. **README.md** — setup, methods, and usage.

## Dataset and prediction point

The CSV contains 85,907 rows and 20 columns; survey dates span August 1–31, 2023. CSAT is complete with values 1–5, but the classes are highly imbalanced. Several optional fields are sparse: customer remarks are missing for about two thirds of rows; order, city, product, and item-price fields for about four fifths; connected handling time for nearly all rows. The training notebook calculates detailed missingness, duplicate, date-parse, and target summaries.

The model estimates satisfaction **after a support response and before survey feedback arrives**. It uses channel, issue category and sub-category, tenure bucket, shift, response delay, and cyclical report-hour and weekday features. Response delay must be known at scoring time, so this is not a prediction at initial ticket creation.

The model excludes survey response date and customer remarks because they may arrive after the outcome or encode it directly. It excludes identifiers and individual employee names to reduce memorization. Sparse order, city, and product fields and the nearly always missing handling-time field are omitted. Permutation importance and group summaries describe associations, not causal effects.

## GitHub and Colab links

Repository: https://github.com/harshpaul1999-tech/DeepCSAT-E-Commerce-Customer-Satisfaction-Prediction

Open the notebooks directly in Google Colab:

- Training and evaluation: https://colab.research.google.com/github/harshpaul1999-tech/DeepCSAT-E-Commerce-Customer-Satisfaction-Prediction/blob/main/DeepCSAT_E_Commerce_Customer_Satisfaction_Score_Prediction.ipynb
- Prediction: https://colab.research.google.com/github/harshpaul1999-tech/DeepCSAT-E-Commerce-Customer-Satisfaction-Prediction/blob/main/DeepCSAT_Customer_Satisfaction_Prediction_Colab.ipynb

## Run the training notebook

Requirements: Python 3.10 or newer, pandas, NumPy, scikit-learn, TensorFlow, matplotlib, seaborn, joblib, and Jupyter. Install them with:

    python -m pip install pandas numpy scikit-learn tensorflow matplotlib seaborn joblib jupyter

Open the training notebook in Colab and upload the included CSV when prompted. To run locally, start Jupyter from this repository with `jupyter notebook`, open the training notebook, and execute cells top to bottom. Preprocessing is fitted on the training split only. A stratified 80/20 holdout is used; class weights, early stopping, and learning-rate reduction address class imbalance and training convergence.

Evaluation includes accuracy, balanced accuracy, macro and weighted F1, mean absolute error, quadratic weighted kappa, per-class precision/recall, a confusion matrix, and comparison with an always-majority baseline. Held-out permutation importance and grouped service summaries support interpretation. Results are produced by running the notebook; no unrun performance claims are presented here.

Training saves **deepcsat_model_bundle.zip** with the Keras model, fitted scikit-learn preprocessing pipeline, and feature metadata. Colab offers the bundle for download.

## Make predictions

Open the separate prediction notebook in Colab. Upload the model bundle and optionally a CSV of new interactions. Without an input CSV, it scores a clearly labeled synthetic example. Locally, place the bundle and optional CSV beside the notebook or edit the path settings.

The prediction notebook saves **deepcsat_predictions.csv** with the most likely score, its probability, probability-weighted expected score, and probabilities for scores 1–5. Required source fields are channel_name, category, Sub-category, Tenure Bucket, Agent Shift, Issue_reported at, and issue_responded. Missing values are accepted and imputed. Keep training and prediction package versions compatible because the preprocessing pipeline is serialized with joblib.

## Limitations

The holdout is a stratified random split, not a time-based estimate. The dataset covers one month, so later-month drift is unmeasured. Accuracy alone is misleading under severe class imbalance; inspect minority-score recall and confusion patterns before operational use. Predictions should support service review, not replace direct customer feedback.

## Reference

[DeepCSAT — E-Commerce Customer Satisfaction Prediction](https://github.com/Aks18had/DeepCSAT-E-Commerce-Customer-Satisfaction-Prediction). Its repository lists four files. This project is independently authored for the attached CSV and the supplied rubric.
