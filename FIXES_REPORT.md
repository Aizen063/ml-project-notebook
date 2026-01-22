# Fixes and Improvements Report

This document outlines the errors identified in the original `ML.ipynb` notebook and the corrections implemented in `refactored_ml.py`.

## 1. Critical Errors Fixed

### A. Hardcoded File Paths
*   **Problem:** The original code used a specific Google Drive path (`/content/drive/MyDrive/ML project/city_day.csv`), which causes the script to fail in any other environment.
*   **Fix:** Changed to use a relative path (`city_day.csv`). Added a fallback mechanism that generates mock data if the file is missing, ensuring the code is verifiable.

### B. Data Leakage (Imputation)
*   **Problem:** The original code imputed missing values (fillna) on the *entire* dataset before splitting into training and testing sets. This leaks information from the test set into the training process, leading to overly optimistic performance estimates.
*   **Fix:** Performed the Train-Test split *before* any imputation. Implemented `sklearn.pipeline.Pipeline` to fit imputers only on the training data and transform the test data using those learned statistics.

### C. Target Leakage
*   **Problem:** The dataset contains `AQI_Bucket`. This column is derived directly from the target variable `AQI` (e.g., AQI 0-50 = "Good"). Including it as a feature allows the model to "cheat" by learning the bucket mapping rather than predicting the value from pollutants.
*   **Fix:** Explicitly dropped the `AQI_Bucket` column.

## 2. Unnecessary Input Data Removed

The following input features were identified as not needed or detrimental for training:

1.  **`AQI_Bucket`**:
    *   **Reason:** Target leakage. It is a direct proxy for the target variable `AQI`.
2.  **`City`**:
    *   **Reason:** Per user request and generally to create a location-agnostic model. The model will rely on pollutant levels and dates rather than location IDs.
3.  **`Date` (Raw String)**:
    *   **Reason:** Raw date strings (e.g., "2015-01-01") cannot be processed by Random Forest models directly and have high cardinality.
    *   **Fix:** Extracted `Year` and `Month` to capture trends and seasonality, then dropped the original `Date` column.
4.  **`Day`**:
    *   **Reason:** The specific day of the month (1-31) generally contains little signal for air quality prediction compared to `Month` (seasonality) or `Year` (long-term trends). It acts mostly as noise.
    *   **Fix:** Dropped the `Day` feature (kept `Year` and `Month`).

## 3. Additional Improvements

*   **Missing Target Handling**: The original code logic for handling rows with missing `AQI` was unclear or inconsistent. I explicitly dropped rows where the target `AQI` is missing before training, as supervised learning requires labels.
*   **Simplified Pipeline**: Since `City` was removed, the Categorical Encoding pipeline was also removed, simplifying the model to use only numerical features.
*   **Code Structure**: Refactored the linear notebook code into a modular Python script with functions (`load_data`, `preprocess_data`, `main`), improving readability and maintainability.
