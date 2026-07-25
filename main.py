import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    # ---------------------------------------------------------
    # 1. Load and inspect the dataset.
    # ---------------------------------------------------------
    print("--- Step 1: Loading Dataset ---")
    # Note: Even though the extension is .xls, inspection shows it contains CSV formatted data.
    # Therefore, pd.read_csv is used.
    try:
        df = pd.read_csv('data.xls')
        print("Dataset loaded successfully.")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("\nDataset Info:")
    df.info()
    print("\nDataset Head:")
    print(df.head())

    # ---------------------------------------------------------
    # 2. Clean the dataset
    # ---------------------------------------------------------
    print("\n--- Step 2: Cleaning Dataset ---")
    
    # Handle missing values by dropping any rows with NaNs
    initial_shape = df.shape
    df = df.dropna()
    print(f"Dropped {initial_shape[0] - df.shape[0]} rows with missing values.")

    # Remove duplicate records
    dup_shape = df.shape
    df = df.drop_duplicates()
    print(f"Dropped {dup_shape[0] - df.shape[0]} duplicate rows.")

    # Identify and handle obvious outliers (using IQR method on the target 'price')
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outlier_shape = df.shape
    df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]
    print(f"Removed {outlier_shape[0] - df.shape[0]} outliers based on price IQR.")
    print(f"Final cleaned dataset shape: {df.shape}")

    # ---------------------------------------------------------
    # 3. Preprocess the data
    # ---------------------------------------------------------
    print("\n--- Step 3: Preprocessing Data ---")
    
    # Drop 'date' as it's not directly useful as a numerical/categorical feature for simple LR
    if 'date' in df.columns:
        df = df.drop('date', axis=1)

    # Separate features (X) and target variable (y)
    X = df.drop('price', axis=1)
    y = df['price']

    # Encode categorical features if present
    # We will use LabelEncoder to convert text (like city, street) into numeric values
    categorical_cols = X.select_dtypes(include=['object']).columns
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
    print(f"Encoded categorical features: {list(categorical_cols)}")

    # Scale numerical features if required
    # StandardScaler ensures all numerical features have mean=0 and variance=1
    numerical_cols = X.columns.difference(categorical_cols)
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    print(f"Scaled numerical features: {list(numerical_cols)}")

    # ---------------------------------------------------------
    # 4. Split the dataset into training and testing sets
    # ---------------------------------------------------------
    print("\n--- Step 4: Splitting Dataset ---")
    # 80% training data, 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size:  {X_test.shape[0]}")

    # ---------------------------------------------------------
    # 5. Train a Linear Regression model
    # ---------------------------------------------------------
    print("\n--- Step 5: Training Model ---")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Linear Regression model trained successfully.")

    # ---------------------------------------------------------
    # 6 & 7. Evaluate the model and Display metrics
    # ---------------------------------------------------------
    print("\n--- Step 6 & 7: Evaluating Model ---")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("Model Evaluation Metrics:")
    print(f"  MAE (Mean Absolute Error):       {mae:,.2f}")
    print(f"  MSE (Mean Squared Error):        {mse:,.2f}")
    print(f"  RMSE (Root Mean Squared Error):  {rmse:,.2f}")
    print(f"  R² Score:                        {r2:.4f}")

    # ---------------------------------------------------------
    # 8. Ask the user to enter feature values
    # ---------------------------------------------------------
    print("\n--- Step 8: User Input for Prediction ---")
    print("Please enter the following feature values to predict a house price:")
    
    user_input = {}
    for col in X.columns:
        if col in categorical_cols:
            # Show a sample category so the user knows what to type
            sample_val = encoders[col].classes_[0]
            val = input(f"{col} (categorical, e.g. '{sample_val}'): ")
            
            # Encode user input using the fitted LabelEncoder
            try:
                val_encoded = encoders[col].transform([val])[0]
            except ValueError:
                print(f"  [!] Warning: Unseen category '{val}'. Defaulting to '{sample_val}'.")
                val_encoded = encoders[col].transform([sample_val])[0]
                
            user_input[col] = val_encoded
        else:
            val = input(f"{col} (numerical): ")
            try:
                user_input[col] = float(val)
            except ValueError:
                print(f"  [!] Invalid input for {col}, defaulting to 0.0")
                user_input[col] = 0.0

    # ---------------------------------------------------------
    # 9. Predict house price based on user input
    # ---------------------------------------------------------
    print("\n--- Step 9: Prediction ---")
    
    # Convert dictionary to DataFrame (ensure columns are in the same order)
    user_df = pd.DataFrame([user_input], columns=X.columns)
    
    # We must also scale the user's numerical input using the fitted StandardScaler
    user_df[numerical_cols] = scaler.transform(user_df[numerical_cols])
    
    # Perform the prediction
    predicted_price = model.predict(user_df)[0]
    
    # Display the result
    print(f"\n=> The predicted house price is: ${predicted_price:,.2f}")

if __name__ == "__main__":
    main()
