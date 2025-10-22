"""
Train NFL game prediction models.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import xgboost as xgb
import joblib
from loguru import logger
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath='nfl_historical_full_features.csv'):
    """Load the enhanced NFL dataset."""
    logger.info(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    logger.success(f"Loaded {len(df)} games with {len(df.columns)} features")
    return df


def prepare_features(df):
    """Prepare features and target variable."""
    logger.info("Preparing features and target variable...")

    # Filter to finished games only
    df_finished = df[df['is_finished'] == True].copy()
    logger.info(f"Filtered to {len(df_finished)} finished games")

    # Create target variable (1 = home win, 0 = away win)
    df_finished['home_win'] = (df_finished['home_score'] > df_finished['away_score']).astype(int)

    # Select important features
    feature_cols = [
        # ELO ratings (strongest predictor)
        'home_elo', 'away_elo', 'elo_diff',

        # Betting lines
        'home_spread',

        # Recent form (rolling averages)
        'home_rolling_avg_points_scored', 'away_rolling_avg_points_scored',
        'home_rolling_avg_points_allowed', 'away_rolling_avg_points_allowed',
        'home_rolling_5game_points_scored', 'away_rolling_5game_points_scored',
        'home_rolling_5game_points_allowed', 'away_rolling_5game_points_allowed',

        # Season performance
        'home_season_avg_points_scored', 'away_season_avg_points_scored',
        'home_season_avg_points_allowed', 'away_season_avg_points_allowed',

        # Current season record
        'home_wins', 'away_wins',
        'home_losses', 'away_losses',

        # Team efficiency
        'home_adv_yards_per_play', 'away_adv_yards_per_play',
        'home_adv_yards_per_pass_attempt', 'away_adv_yards_per_pass_attempt',
        'home_adv_yards_per_rush_attempt', 'away_adv_yards_per_rush_attempt',

        # Trends
        'home_adv_points_trend', 'away_adv_points_trend',

        # Situational
        'divisional_game', 'conference_game', 'prime_time',

        # Environmental (if available)
        'temp', 'wind'
    ]

    # Keep only features that exist and have data
    available_features = [col for col in feature_cols if col in df_finished.columns]
    logger.info(f"Using {len(available_features)} features")

    # Create feature matrix
    X = df_finished[available_features].copy()
    y = df_finished['home_win'].copy()

    # Handle missing values
    logger.info("Handling missing values...")

    # For numeric columns, fill with median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if X[col].isnull().sum() > 0:
            median_val = X[col].median()
            X[col].fillna(median_val, inplace=True)
            logger.info(f"Filled {col} missing values with median: {median_val:.2f}")

    logger.success(f"Feature matrix: {X.shape}, Target: {y.shape}")
    logger.info(f"Home win rate: {y.mean():.1%}")

    return X, y, df_finished, available_features


def split_data(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """Split data into train, validation, and test sets."""
    logger.info("Splitting data...")

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Second split: separate validation from training
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )

    logger.info(f"Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    logger.info(f"Validation: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
    logger.info(f"Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    """Scale features using StandardScaler."""
    logger.info("Scaling features...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def train_logistic_regression(X_train, y_train, X_val, y_val):
    """Train Logistic Regression baseline."""
    logger.info("\n[MODEL 1/4] Training Logistic Regression...")

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    train_acc = model.score(X_train, y_train)
    val_acc = model.score(X_val, y_val)

    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Val Accuracy: {val_acc:.4f}")

    return model, val_acc


def train_random_forest(X_train, y_train, X_val, y_val):
    """Train Random Forest."""
    logger.info("\n[MODEL 2/4] Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    train_acc = model.score(X_train, y_train)
    val_acc = model.score(X_val, y_val)

    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Val Accuracy: {val_acc:.4f}")

    return model, val_acc


def train_gradient_boosting(X_train, y_train, X_val, y_val):
    """Train Gradient Boosting."""
    logger.info("\n[MODEL 3/4] Training Gradient Boosting...")

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate
    train_acc = model.score(X_train, y_train)
    val_acc = model.score(X_val, y_val)

    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Val Accuracy: {val_acc:.4f}")

    return model, val_acc


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost."""
    logger.info("\n[MODEL 4/4] Training XGBoost...")

    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)

    # Evaluate
    train_acc = model.score(X_train, y_train)
    val_acc = model.score(X_val, y_val)

    logger.info(f"Train Accuracy: {train_acc:.4f}")
    logger.info(f"Val Accuracy: {val_acc:.4f}")

    return model, val_acc


def evaluate_model(model, X_test, y_test, model_name, feature_names=None):
    """Comprehensive model evaluation."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluating {model_name} on Test Set")
    logger.info(f"{'='*60}")

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    logger.info(f"Accuracy:  {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1 Score:  {f1:.4f}")
    logger.info(f"ROC AUC:   {roc_auc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info("\nConfusion Matrix:")
    logger.info(f"TN: {cm[0,0]}, FP: {cm[0,1]}")
    logger.info(f"FN: {cm[1,0]}, TP: {cm[1,1]}")

    # Classification Report
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))

    results = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }

    return results


def plot_feature_importance(model, feature_names, model_name, top_n=20):
    """Plot feature importance."""
    logger.info(f"\nAnalyzing feature importance for {model_name}...")

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        plt.figure(figsize=(12, 8))
        plt.title(f'Top {top_n} Feature Importances - {model_name}')
        plt.barh(range(top_n), importances[indices])
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(f'models/{model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Top 10 features for {model_name}:")
        for i in range(min(10, top_n)):
            logger.info(f"  {i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")


def main():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("NFL GAME PREDICTION MODEL TRAINING")
    logger.info("=" * 60)

    # Load data
    df = load_data()

    # Prepare features
    X, y, df_finished, feature_names = prepare_features(df)

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # Scale features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(X_train, X_val, X_test)

    # Train models
    models = {}

    # Logistic Regression
    lr_model, lr_val_acc = train_logistic_regression(X_train_scaled, y_train, X_val_scaled, y_val)
    models['Logistic_Regression'] = (lr_model, lr_val_acc, True)  # True = needs scaling

    # Random Forest
    rf_model, rf_val_acc = train_random_forest(X_train, y_train, X_val, y_val)
    models['Random_Forest'] = (rf_model, rf_val_acc, False)  # False = no scaling needed

    # Gradient Boosting
    gb_model, gb_val_acc = train_gradient_boosting(X_train, y_train, X_val, y_val)
    models['Gradient_Boosting'] = (gb_model, gb_val_acc, False)

    # XGBoost
    xgb_model, xgb_val_acc = train_xgboost(X_train, y_train, X_val, y_val)
    models['XGBoost'] = (xgb_model, xgb_val_acc, False)

    # Find best model
    best_model_name = max(models, key=lambda k: models[k][1])
    best_model, best_val_acc, needs_scaling = models[best_model_name]

    logger.info("\n" + "=" * 60)
    logger.info("VALIDATION RESULTS SUMMARY")
    logger.info("=" * 60)
    for name, (model, val_acc, _) in models.items():
        logger.info(f"{name}: {val_acc:.4f}")
    logger.success(f"\nBest Model: {best_model_name} ({best_val_acc:.4f})")

    # Evaluate all models on test set
    logger.info("\n" + "=" * 60)
    logger.info("TEST SET EVALUATION")
    logger.info("=" * 60)

    results = []
    for name, (model, _, needs_scaling) in models.items():
        X_test_input = X_test_scaled if needs_scaling else X_test
        result = evaluate_model(model, X_test_input, y_test, name, feature_names)
        results.append(result)

    # Plot feature importance for tree-based models
    for name, (model, _, needs_scaling) in models.items():
        if name in ['Random_Forest', 'Gradient_Boosting', 'XGBoost']:
            plot_feature_importance(model, feature_names, name)

    # Save best model
    logger.info("\n" + "=" * 60)
    logger.info("SAVING MODELS")
    logger.info("=" * 60)

    # Save best model
    joblib.dump(best_model, f'models/best_model_{best_model_name}.pkl')
    logger.success(f"Saved: models/best_model_{best_model_name}.pkl")

    # Save scaler if needed
    if needs_scaling:
        joblib.dump(scaler, 'models/scaler.pkl')
        logger.success("Saved: models/scaler.pkl")

    # Save all models
    for name, (model, _, _) in models.items():
        joblib.dump(model, f'models/{name}.pkl')
        logger.info(f"Saved: models/{name}.pkl")

    # Save results summary
    results_df = pd.DataFrame(results)
    results_df.to_csv('models/model_comparison.csv', index=False)
    logger.success("Saved: models/model_comparison.csv")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 60)

    return models, results


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    models, results = main()
