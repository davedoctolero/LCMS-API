from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np

from prophet import Prophet
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# -----------------------------
# Regression Endpoint
# -----------------------------
@app.route("/predict", methods=["GET"])
def predict_leave():
    try:
        # -----------------------------
        # 1. Load and preprocess dataset
        # -----------------------------
        file_path = "leave_data.xlsx"
        df = pd.read_excel(file_path, sheet_name="Sheet1")

        # Convert Excel date serials to datetime
        def excel_date_to_datetime(x):
            try:
                if pd.isna(x):
                    return np.nan
                if isinstance(x, (int, float)):
                    return pd.to_datetime("1899-12-30") + pd.to_timedelta(x, unit="D")
                return pd.to_datetime(x, errors="coerce")
            except Exception:
                return np.nan

        df["Start Date"] = df["Start Date"].apply(excel_date_to_datetime)
        df = df.dropna(subset=["Start Date"])  # drop rows with missing dates

        # Extract year and month
        df["Year"] = df["Start Date"].dt.year
        df["MonthNum"] = df["Start Date"].dt.month

        # Aggregate monthly leave count
        monthly_data = (
            df.groupby(["Year", "MonthNum"])
            .size()
            .reset_index(name="Leave_Count")
            .sort_values(["Year", "MonthNum"])
            .reset_index(drop=True)
        )

        # Create datetime column
        monthly_data["Date"] = pd.to_datetime(
            dict(
                year=monthly_data["Year"].astype(int),
                month=monthly_data["MonthNum"].astype(int),
                day=1
            )
        )

        prophet_data = monthly_data.rename(columns={"Date": "ds", "Leave_Count": "y"})[["ds", "y"]]

        # -----------------------------
        # 2. Train Prophet model
        # -----------------------------
        from prophet import Prophet
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode='multiplicative'
        )
        model.fit(prophet_data)

        # -----------------------------
        # 3. Compute metrics on historical data
        # -----------------------------
        forecast_full = model.predict(prophet_data[['ds']])
        y_true = prophet_data['y']
        y_pred = forecast_full['yhat']

        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)

        metrics = {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 3)
        }

        # -----------------------------
        # 4. Predict for requested month
        # -----------------------------
        year = int(request.args.get("year"))
        month = int(request.args.get("month"))
        target_date = pd.to_datetime(f"{year}-{month:02d}-01")
        future_df = pd.DataFrame({"ds": [target_date]})
        forecast_target = model.predict(future_df)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
        forecast_target[["yhat","yhat_lower"]] = forecast_target[["yhat","yhat_lower"]].clip(lower=0)

        # -----------------------------
        # 5. Return response
        # -----------------------------
        result = {
            "date": forecast_target["ds"].iloc[0].strftime("%Y-%m-%d"),
            "predicted_leave_count": round(float(forecast_target["yhat"].iloc[0]), 2),
            "lower_bound": round(float(forecast_target["yhat_lower"].iloc[0]), 2),
            "upper_bound": round(float(forecast_target["yhat_upper"].iloc[0]), 2),
            "metrics": metrics
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# -----------------------------
# Classification Endpoint
# -----------------------------
@app.route("/predict_peak_leave_type", methods=["GET"])
def predict_peak_leave_type():
    try:
        # -----------------------------
        # 1. Load dataset and preprocess
        # -----------------------------
        df = pd.read_excel("leave_data.xlsx")
        df['Start Date'] = pd.to_datetime(df['Start Date'], errors='coerce')
        df = df.dropna(subset=['Start Date'])
        df['MonthNum'] = df['Start Date'].dt.month.astype(int)

        # -----------------------------
        # 2. Encode month and leave type
        # -----------------------------
        le_month = LabelEncoder()
        le_leave_type = LabelEncoder()

        df['Month_enc'] = le_month.fit_transform(df['MonthNum'])
        df['Leave_enc'] = le_leave_type.fit_transform(df['Leave Type'])

        # -----------------------------
        # 3. Train Random Forest classifier
        # -----------------------------
        X = df[['Month_enc']]
        y = df['Leave_enc']
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(X, y)

        # -----------------------------
        # 4. Predict requested month
        # -----------------------------
        month = int(request.args.get("month"))
        if month in le_month.classes_:
            month_enc = le_month.transform([month])[0]
            pred_encoded = clf.predict([[month_enc]])
            pred_leave_type = le_leave_type.inverse_transform(pred_encoded)[0]
        else:
            pred_leave_type = "Unknown"

        # -----------------------------
        # 5. Compute metrics on training data
        # -----------------------------
        y_pred = clf.predict(X)
        metrics = {
            "accuracy": round(accuracy_score(y, y_pred),2),
            "precision": round(precision_score(y, y_pred, average='weighted', zero_division=0),2),
            "recall": round(recall_score(y, y_pred, average='weighted', zero_division=0),2),
            "f1_score": round(f1_score(y, y_pred, average='weighted', zero_division=0),2)
        }

        # -----------------------------
        # 6. Return response
        # -----------------------------
        result = {
            "month": month,
            "predicted_peak_leave_type": pred_leave_type,
            "metrics": metrics
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
