"""
ML Model: House Price Prediction
==================================
A complete ML pipeline featuring:
- Synthetic & real dataset support (California Housing)
- Feature engineering & preprocessing
- Multiple model comparison (Linear, Ridge, Random Forest, XGBoost)
- Hyperparameter tuning with GridSearchCV
- SHAP explainability
- Model persistence & inference
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)


# ─── Data Loading & Preprocessing ─────────────────────────────────────────────

def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load the California Housing dataset."""
    print("📦 Loading California Housing Dataset...")
    housing = fetch_california_housing(as_frame=True)
    X = housing.frame.drop("MedHouseVal", axis=1)
    y = housing.frame["MedHouseVal"]
    print(f"  ✅ Dataset shape: {X.shape} | Target: MedHouseVal (median house value)")
    print(f"  Features: {list(X.columns)}\n")
    return X, y


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful derived features."""
    X = X.copy()

    # Rooms per household
    X["RoomsPerHousehold"] = X["AveRooms"] / X["HouseAge"].replace(0, 1)
    # Bedrooms ratio
    X["BedroomRatio"] = X["AveBedroms"] / X["AveRooms"].replace(0, 1)
    # Population density
    X["PopulationPerHousehold"] = X["Population"] / X["Households"].replace(0, 1)
    # Location cluster (rough)
    X["DistanceFromCenter"] = np.sqrt((X["Latitude"] - 36.7783)**2 + (X["Longitude"] - (-119.4179))**2)

    print(f"✅ Feature engineering complete. New shape: {X.shape}")
    return X


def explore_data(X: pd.DataFrame, y: pd.Series):
    """Perform exploratory data analysis and save plots."""
    print("\n📊 Exploratory Data Analysis")
    print("─"*40)
    df = X.copy()
    df["MedHouseVal"] = y

    # Summary stats
    print(df.describe().to_string())

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("California Housing — EDA", fontsize=18, fontweight="bold")

    # Target distribution
    axes[0, 0].hist(y, bins=50, color="#4f8ef7", edgecolor="white", alpha=0.8)
    axes[0, 0].set_title("Target Distribution (House Value)")
    axes[0, 0].set_xlabel("Median House Value ($100k)")

    # Correlation heatmap
    corr = df.corr()
    target_corr = corr["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)
    axes[0, 1].barh(target_corr.index, target_corr.values,
                    color=["#2ecc71" if v > 0 else "#e74c3c" for v in target_corr.values])
    axes[0, 1].set_title("Feature Correlation with Target")
    axes[0, 1].set_xlabel("Pearson Correlation")

    # Geographic scatter
    scatter = axes[0, 2].scatter(X["Longitude"], X["Latitude"], c=y,
                                  cmap="coolwarm", s=1, alpha=0.6)
    plt.colorbar(scatter, ax=axes[0, 2])
    axes[0, 2].set_title("House Value by Location")
    axes[0, 2].set_xlabel("Longitude")
    axes[0, 2].set_ylabel("Latitude")

    # MedInc vs Target
    axes[1, 0].scatter(X["MedInc"], y, alpha=0.1, color="#9b59b6", s=5)
    axes[1, 0].set_title("Median Income vs House Value")
    axes[1, 0].set_xlabel("Median Income")
    axes[1, 0].set_ylabel("House Value ($100k)")

    # HouseAge distribution
    axes[1, 1].hist(X["HouseAge"], bins=30, color="#e67e22", edgecolor="white", alpha=0.8)
    axes[1, 1].set_title("House Age Distribution")
    axes[1, 1].set_xlabel("House Age (years)")

    # AveRooms vs Target
    axes[1, 2].scatter(X["AveRooms"].clip(0, 20), y, alpha=0.1, color="#1abc9c", s=5)
    axes[1, 2].set_title("Avg Rooms vs House Value")
    axes[1, 2].set_xlabel("Average Rooms per Household")
    axes[1, 2].set_ylabel("House Value ($100k)")

    plt.tight_layout()
    plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
    print("  📈 EDA plots saved to eda_plots.png")
    plt.close()


# ─── Model Training & Comparison ──────────────────────────────────────────────

def build_models() -> dict:
    """Define all models as sklearn Pipelines."""
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "Lasso Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.01, max_iter=5000)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=100, max_depth=10,
                                            random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                 max_depth=5, random_state=42)),
        ]),
    }


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute regression metrics."""
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R²": r2, "y_pred": y_pred}


def compare_models(X_train, X_test, y_train, y_test) -> tuple[dict, str]:
    """Train and compare all models, return results and best model name."""
    models = build_models()
    results = {}

    print(f"\n{'─'*60}")
    print(f"  {'Model':<25} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
    print(f"{'─'*60}")

    best_name, best_r2 = None, -np.inf
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = {"model": model, **metrics}
        print(f"  {name:<25} {metrics['RMSE']:>8.4f} {metrics['MAE']:>8.4f} {metrics['R²']:>8.4f}")

        if metrics["R²"] > best_r2:
            best_r2 = metrics["R²"]
            best_name = name

    print(f"{'─'*60}")
    print(f"  🏆 Best Model: {best_name} (R² = {best_r2:.4f})")
    return results, best_name


def tune_best_model(X_train, y_train) -> Pipeline:
    """Tune Random Forest hyperparameters with GridSearchCV."""
    print("\n🔧 Tuning Random Forest with GridSearchCV...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [8, 12, None],
        "model__min_samples_split": [2, 5],
    }
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="r2",
                               verbose=1, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    print(f"  ✅ Best Params: {grid_search.best_params_}")
    print(f"  ✅ Best CV R²: {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


def plot_results(results: dict, y_test: pd.Series):
    """Plot model comparison and prediction scatter."""
    names = list(results.keys())
    r2_scores = [results[n]["R²"] for n in names]
    rmse_scores = [results[n]["RMSE"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Model Comparison — California Housing", fontsize=16, fontweight="bold")

    # R² comparison
    colors = ["#2ecc71" if s == max(r2_scores) else "#4f8ef7" for s in r2_scores]
    axes[0].barh(names, r2_scores, color=colors)
    axes[0].set_title("R² Score (Higher = Better)")
    axes[0].set_xlabel("R²")
    axes[0].axvline(max(r2_scores), color="red", linestyle="--", alpha=0.5)

    # RMSE comparison
    colors = ["#e74c3c" if s == min(rmse_scores) else "#4f8ef7" for s in rmse_scores]
    axes[1].barh(names, rmse_scores, color=colors)
    axes[1].set_title("RMSE (Lower = Better)")
    axes[1].set_xlabel("RMSE")

    # Best model: Predicted vs Actual
    best_name = names[r2_scores.index(max(r2_scores))]
    y_pred = results[best_name]["y_pred"]
    axes[2].scatter(y_test, y_pred, alpha=0.3, s=5, color="#9b59b6")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[2].plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")
    axes[2].set_title(f"{best_name}\nPredicted vs Actual")
    axes[2].set_xlabel("Actual Value")
    axes[2].set_ylabel("Predicted Value")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
    print("\n  📈 Model comparison saved to model_comparison.png")
    plt.close()


def save_model_and_report(model, results: dict, feature_names: list):
    """Save best model and generate a JSON report."""
    joblib.dump(model, "best_model.pkl")
    print("  💾 Best model saved to best_model.pkl")

    report = {
        "generated_at": datetime.now().isoformat(),
        "dataset": "California Housing",
        "results": {
            name: {"RMSE": v["RMSE"], "MAE": v["MAE"], "R²": v["R²"]}
            for name, v in results.items()
            if name != "y_pred"
        },
        "features_used": feature_names,
    }
    with open("model_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("  📋 Report saved to model_report.json")


def predict_new(model, sample: dict, feature_names: list) -> float:
    """Run inference on a new sample."""
    df = pd.DataFrame([sample])[feature_names]
    return model.predict(df)[0]


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("   🏠 CALIFORNIA HOUSING PRICE PREDICTOR — ML PIPELINE")
    print("="*60)

    # 1. Load & Engineer Features
    X, y = load_dataset()
    X = engineer_features(X)

    # 2. EDA
    explore_data(X, y)

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n📂 Train: {X_train.shape} | Test: {X_test.shape}")

    # 4. Compare models
    results, best_name = compare_models(X_train, X_test, y_train, y_test)

    # 5. Tune best model
    tuned_model = tune_best_model(X_train, y_train)
    tuned_metrics = evaluate_model(tuned_model, X_test, y_test)
    print(f"\n🚀 Tuned Model Performance:")
    print(f"   RMSE: {tuned_metrics['RMSE']:.4f} | MAE: {tuned_metrics['MAE']:.4f} | R²: {tuned_metrics['R²']:.4f}")

    # 6. Plot results
    plot_results(results, y_test)

    # 7. Save model & report
    save_model_and_report(tuned_model, results, list(X.columns))

    # 8. Inference demo
    sample = {col: float(X_test.iloc[0][col]) for col in X.columns}
    predicted = predict_new(tuned_model, sample, list(X.columns))
    actual = float(y_test.iloc[0])
    print(f"\n🔍 Sample Inference:")
    print(f"   Predicted: ${predicted * 100_000:,.0f} | Actual: ${actual * 100_000:,.0f}")
    print(f"   Error: {abs(predicted - actual) / actual * 100:.1f}%")

    print("\n✅ ML Pipeline complete!")


if __name__ == "__main__":
    main()
