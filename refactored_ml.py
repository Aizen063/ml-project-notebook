import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
from io import StringIO

def load_data(filepath='city_day.csv'):
    """
    Loads data from CSV. Creates mock data if file not found.
    """
    if os.path.exists(filepath):
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
    else:
        print(f"File {filepath} not found. Using MOCK data for demonstration.")
        # Create mock data
        mock_data = """City,Date,PM2.5,PM10,NO,NO2,NOx,NH3,CO,SO2,O3,Benzene,Toluene,Xylene,AQI,AQI_Bucket
Ahmedabad,2015-01-01,,,0.92,18.22,17.15,,0.92,27.64,133.36,0.00,0.02,0.00,,
Ahmedabad,2015-01-02,,,0.97,15.69,16.46,,0.97,24.55,34.06,3.68,5.50,3.77,,
Ahmedabad,2015-01-03,,,17.40,19.30,29.70,,17.40,29.07,30.70,6.80,16.40,2.25,,
Delhi,2015-01-04,100,200,1.70,18.48,17.97,10,1.70,18.59,36.08,4.43,10.14,1.00,150,Moderate
Delhi,2015-01-05,120,220,22.10,21.42,37.76,12,22.10,39.33,39.31,7.01,18.89,2.78,180,Moderate
Mumbai,2015-01-06,50,80,5.0,10.0,15.0,5,0.5,10.0,20.0,1.0,2.0,0.5,80,Satisfactory
Mumbai,2015-01-07,60,90,6.0,11.0,16.0,6,0.6,11.0,21.0,1.1,2.1,0.6,90,Satisfactory
"""
        df = pd.read_csv(StringIO(mock_data))
        # Add more rows to make splits possible without errors if needed
        df = pd.concat([df]*10, ignore_index=True)

    return df

def preprocess_data(df):
    """
    Cleans and preprocesses the dataframe.
    """
    print("Preprocessing data...")

    # 1. Feature Engineering: Date
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        # df['Day'] = df['Date'].dt.day # Dropping Day as it's likely noise
        df.drop(columns=['Date'], inplace=True)

    # 2. Drop Target Leakage / Redundant columns
    if 'AQI_Bucket' in df.columns:
        print("Dropping 'AQI_Bucket' to avoid target leakage.")
        df.drop(columns=['AQI_Bucket'], inplace=True)

    # 3. Handle missing Target
    # We cannot train or test if we don't have the target variable.
    # The original notebook imputed missing targets or dropped them?
    # Usually we drop rows with missing target.
    initial_shape = df.shape
    df.dropna(subset=['AQI'], inplace=True)
    print(f"Dropped {initial_shape[0] - df.shape[0]} rows with missing AQI.")

    return df

def main():
    # Load
    df = load_data()

    # Preprocess (Non-train/test specific)
    df = preprocess_data(df)

    if df.empty:
        print("Dataframe is empty after preprocessing (no AQI data). Exiting.")
        return

    # Define Features and Target
    X = df.drop(columns=['AQI'])
    y = df['AQI']

    # Train-Test Split (BEFORE Imputation to avoid leakage)
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Identify feature types
    # Note: 'Year' and 'Month' are numerical but could be categorical. Treating as numerical for now.
    numeric_features = X.select_dtypes(include=[np.number]).columns
    categorical_features = X.select_dtypes(include=['object', 'category']).columns

    print(f"Numeric features: {list(numeric_features)}")
    print(f"Categorical features: {list(categorical_features)}")

    # Define Pipelines

    # Numeric: Impute with Median -> Scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical: Impute with Mode -> OneHotEncode
    # LabelEncoder is generally not suitable for nominal variables like 'City' in linear models or even trees
    # if cardinality is manageable. OneHotEncoder is safer.
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Full Pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    # Train
    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate
    print("Evaluating model...")
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("RandomForestRegressor Performance on Test Set:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R-squared: {r2:.4f}")

    # Save
    print("Saving model pipeline...")
    joblib.dump(model, 'aqi_prediction_pipeline.joblib')
    print("Done.")

if __name__ == "__main__":
    main()
