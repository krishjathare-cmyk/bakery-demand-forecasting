from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "bakery_sales_revised.csv"
PROCESSED_DATA = ROOT / "data" / "processed" / "daily_item_totals.csv"
MODEL_PATH = ROOT / "mlmodel.pkl"
METRICS_PATH = ROOT / "model_metrics.csv"


def build_daily_item_totals() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA)
    df["Date"] = pd.to_datetime(df["date_time"]).dt.date

    daily_items = df.pivot_table(
        index="Date",
        columns="Item",
        aggfunc="size",
        fill_value=0,
    ).reset_index()

    weekday_weekend = df.groupby("Date")["weekday_weekend"].first().reset_index()
    final_df = pd.merge(daily_items, weekday_weekend, on="Date")
    final_df["Date"] = pd.to_datetime(final_df["Date"])
    final_df = final_df.sort_values("Date").reset_index(drop=True)
    final_df.to_csv(PROCESSED_DATA, index=False)
    return final_df


def item_columns_for(df: pd.DataFrame) -> list[str]:
    excluded = {
        "Date",
        "weekday_weekend",
        "Weekday_num",
        "Weekend",
        "Month",
        "Day",
        "WeekOfYear",
        "TotalDemand",
        "TotalDemand_lag_1",
        "TotalDemand_lag_7",
        "TotalDemand_roll_7",
        "TotalDemand_roll_14",
    }
    return [column for column in df.columns if column not in excluded]


def add_forecasting_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Weekday_num"] = df["Date"].dt.dayofweek
    df["Weekend"] = df["weekday_weekend"].str.lower().eq("weekend").astype(int)
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    item_columns = item_columns_for(df)
    df["TotalDemand"] = df[item_columns].sum(axis=1)
    df["TotalDemand_lag_1"] = df["TotalDemand"].shift(1)
    df["TotalDemand_lag_7"] = df["TotalDemand"].shift(7)
    df["TotalDemand_roll_7"] = df["TotalDemand"].shift(1).rolling(window=7, min_periods=1).mean()
    df["TotalDemand_roll_14"] = df["TotalDemand"].shift(1).rolling(window=14, min_periods=1).mean()

    top_lag_items = df[item_columns].sum().sort_values(ascending=False).head(25).index.tolist()
    item_lag_columns = []
    for item in top_lag_items:
        lag_1 = f"{item}_lag_1"
        lag_7 = f"{item}_lag_7"
        roll_7 = f"{item}_roll_7"
        df[lag_1] = df[item].shift(1)
        df[lag_7] = df[item].shift(7)
        df[roll_7] = df[item].shift(1).rolling(window=7, min_periods=1).mean()
        item_lag_columns.extend([lag_1, lag_7, roll_7])

    df = df.dropna().reset_index(drop=True)

    feature_columns = [
        "Weekday_num",
        "Weekend",
        "Month",
        "Day",
        "WeekOfYear",
        "TotalDemand_lag_1",
        "TotalDemand_lag_7",
        "TotalDemand_roll_7",
        "TotalDemand_roll_14",
    ] + item_lag_columns
    return df, feature_columns, item_columns


def candidate_models() -> dict[str, object]:
    return {
        "ridge_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        ),
        "hist_gradient_boosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                l2_regularization=0.1,
                random_state=42,
            )
        ),
    }


def time_split(X: pd.DataFrame, y: pd.DataFrame, test_size: float = 0.2):
    split_index = int(len(X) * (1 - test_size))
    return X.iloc[:split_index], X.iloc[split_index:], y.iloc[:split_index], y.iloc[split_index:]


def evaluate_model(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    predictions = np.maximum(np.round(model.predict(X_test)), 0)
    return {
        "model_name": name,
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "r2": r2_score(y_test, predictions),
        "fitted_model": model,
    }


def train() -> dict:
    totals_df = build_daily_item_totals()
    feature_df, feature_columns, item_columns = add_forecasting_features(totals_df)

    X = feature_df[feature_columns]
    y = feature_df[item_columns]
    X_train, X_test, y_train, y_test = time_split(X, y)

    results = [
        evaluate_model(name, model, X_train, X_test, y_train, y_test)
        for name, model in candidate_models().items()
    ]
    results = sorted(results, key=lambda row: (row["mae"], row["rmse"]))
    best = results[0]

    metrics_df = pd.DataFrame(
        [
            {
                "model_name": row["model_name"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "r2": row["r2"],
            }
            for row in results
        ]
    )
    metrics_df.to_csv(METRICS_PATH, index=False)

    best["fitted_model"].fit(X, y)
    latest_features = feature_df.iloc[-1][feature_columns].to_dict()

    bundle = {
        "model": best["fitted_model"],
        "model_name": best["model_name"],
        "feature_columns": feature_columns,
        "item_columns": item_columns,
        "latest_features": latest_features,
        "metrics": metrics_df.to_dict(orient="records"),
    }

    with MODEL_PATH.open("wb") as file:
        pickle.dump(bundle, file)

    return bundle


if __name__ == "__main__":
    trained = train()
    print(f"Saved model to {MODEL_PATH}")
    print(f"Best model: {trained['model_name']}")
    print(f"Predicted item columns: {len(trained['item_columns'])}")
    print(f"Metrics saved to {METRICS_PATH}")
    for row in trained["metrics"]:
        print(
            f"{row['model_name']}: "
            f"MAE={row['mae']:.3f}, RMSE={row['rmse']:.3f}, R2={row['r2']:.3f}"
        )
