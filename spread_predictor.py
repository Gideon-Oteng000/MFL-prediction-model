"""
Spread Predictor - NFL Against the Spread (ATS) Model

This module trains and evaluates a machine learning model to predict which NFL team
will cover the spread in a game. It uses the same feature engineering pipeline as
the winner prediction model but optimizes for spread coverage rather than outright wins.

Usage:
    python spread_predictor.py                    # Train and evaluate
    python spread_predictor.py --predict-only     # Use existing model for predictions
    python spread_predictor.py --cv               # Run cross-validation
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

# Import injury scoring module
try:
    from injury_scoring import get_latest_injury_scores, get_team_injury_score
    INJURY_SCORES_AVAILABLE = True
except ImportError:
    INJURY_SCORES_AVAILABLE = False
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
try:
    from sklearn.calibration import calibration_curve
except ImportError:
    # Fallback for older sklearn versions
    from sklearn.metrics import calibration_curve
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib
from loguru import logger
import warnings
warnings.filterwarnings('ignore')


def load_data(data_path='nfl_enhanced_dataset.csv'):
    """
    Load the enhanced NFL dataset.

    Args:
        data_path: Path to the CSV file containing the full dataset

    Returns:
        DataFrame with all game data and features
    """
    logger.info(f"Loading data from {data_path}...")

    if not os.path.exists(data_path):
        logger.error(f"Data file not found: {data_path}")
        logger.info("Please run 'python src/feature_engineering/create_enhanced_dataset.py' first")
        sys.exit(1)

    df = pd.read_csv(data_path)
    logger.success(f"Loaded {len(df)} games with {len(df.columns)} columns")

    return df


def enrich_with_injury_scores(df):
    """
    Add real-time injury scores to the dataset.

    Loads depth-aware injury impact scores from team_injury_impact_weekX.csv
    which accounts for:
    - Starter vs backup status (from depth charts)
    - Game status (Out, Questionable, etc.)
    - Practice participation (Full, Limited, DNP)

    Args:
        df: DataFrame with game data

    Returns:
        DataFrame with injury scores added
    """
    try:
        logger.info("Loading depth-aware injury impact scores...")

        # Find latest team injury impact file
        import glob
        from pathlib import Path

        processed_dir = Path(__file__).parent / "data" / "processed"
        impact_files = sorted(processed_dir.glob("team_injury_impact_week*.csv"))

        if not impact_files:
            logger.warning("No team injury impact files found - trying legacy injury_scoring module")
            # Fallback to old system
            if INJURY_SCORES_AVAILABLE:
                injury_scores = get_latest_injury_scores()
                if injury_scores:
                    df['home_injury_score'] = df['home_team'].apply(
                        lambda team: get_team_injury_score(team, injury_scores)
                    )
                    df['away_injury_score'] = df['away_team'].apply(
                        lambda team: get_team_injury_score(team, injury_scores)
                    )
                    df['injury_differential'] = df['home_injury_score'] - df['away_injury_score']
                    logger.info("Using legacy injury scores")
                    return df
            logger.warning("No injury data available - using zeros")
            df['home_injury_score'] = 0
            df['away_injury_score'] = 0
            df['injury_differential'] = 0
            return df

        # Load the latest impact file
        latest_impact_file = impact_files[-1]
        logger.info(f"Loading: {latest_impact_file.name}")
        impact_df = pd.read_csv(latest_impact_file)

        # Create lookup dictionary
        injury_dict = dict(zip(impact_df['team'], impact_df['total_injury_impact']))

        # Add injury scores to dataframe
        df['home_injury_score'] = df['home_team'].map(injury_dict).fillna(0)
        df['away_injury_score'] = df['away_team'].map(injury_dict).fillna(0)

        # Calculate injury differential (positive = home team more injured)
        df['injury_differential'] = df['home_injury_score'] - df['away_injury_score']

        logger.success(f"Added depth-aware injury scores for {len(injury_dict)} teams")
        logger.info(f"Average home injury score: {df['home_injury_score'].mean():.2f}")
        logger.info(f"Average away injury score: {df['away_injury_score'].mean():.2f}")
        logger.info(f"Max injury impact: {impact_df['total_injury_impact'].max():.2f} ({impact_df.loc[impact_df['total_injury_impact'].idxmax(), 'team']})")

    except Exception as e:
        logger.warning(f"Could not load injury scores: {e}")
        logger.info("Using zeros for injury data")
        df['home_injury_score'] = 0
        df['away_injury_score'] = 0
        df['injury_differential'] = 0

    return df


def create_target_variable(df):
    """
    Create the target variable: whether the home team covers the spread.

    Target definition:
        home_covers = 1 if (home_score + spread) > away_score
        home_covers = 0 otherwise

    Note: In typical betting notation, a negative spread means the team is favored.
    If home_spread = -3, the home team must win by more than 3 points to cover.

    Args:
        df: DataFrame with home_score, away_score, and home_spread columns

    Returns:
        DataFrame with 'cover_spread' target column added
    """
    logger.info("Creating spread coverage target variable...")

    # Only process finished games with valid scores and spreads
    df_with_results = df[
        (df['is_finished'] == True) &
        (df['home_score'].notna()) &
        (df['away_score'].notna()) &
        (df['home_spread'].notna())
    ].copy()

    logger.info(f"Processing {len(df_with_results)} finished games with spread data")

    # Calculate actual margin
    df_with_results['actual_margin'] = df_with_results['home_score'] - df_with_results['away_score']

    # Home team covers if: actual_margin + home_spread > 0
    # Example: home_spread = -3, actual_margin = 4 → 4 + (-3) = 1 > 0 → covers
    # Example: home_spread = -3, actual_margin = 2 → 2 + (-3) = -1 < 0 → doesn't cover
    df_with_results['cover_spread'] = (
        df_with_results['actual_margin'] + df_with_results['home_spread'] > 0
    ).astype(int)

    # Calculate push rate (exactly hits the spread)
    pushes = (df_with_results['actual_margin'] + df_with_results['home_spread'] == 0).sum()
    push_rate = pushes / len(df_with_results) * 100

    cover_rate = df_with_results['cover_spread'].mean()

    logger.info(f"Cover rate: {cover_rate:.2%}")
    logger.info(f"Push rate: {push_rate:.2f}% ({pushes} games)")
    logger.success("Target variable created")

    return df_with_results


def select_features(df):
    """
    Select relevant features for spread prediction.

    Features include:
        - ELO ratings
        - Team performance stats (offense, defense)
        - Advanced metrics (yards per play, efficiency)
        - Situational factors (rest days, home/away, divisional)
        - Injury impacts
        - Stadium/environmental factors
        - The spread itself (to learn market inefficiencies)

    Exclude post-game outcomes like actual scores.

    Args:
        df: Full dataset DataFrame

    Returns:
        List of feature column names
    """
    logger.info("Selecting features for spread prediction...")

    feature_groups = {
        'elo_ratings': [
            'home_elo', 'away_elo', 'elo_diff'
        ],
        'betting_lines': [
            'home_spread'  # Include spread as a feature to learn against market
        ],
        'team_record': [
            'home_wins', 'away_wins', 'home_losses', 'away_losses',
            'home_home_wins', 'home_home_losses',
            'away_away_wins', 'away_away_losses'
        ],
        'rest_schedule': [
            'home_days_rest', 'away_days_rest'
        ],
        'recent_form': [
            'home_last_3_win_pct', 'away_last_3_win_pct',
            'home_avg_margin', 'away_avg_margin'
        ],
        'offensive_efficiency': [
            'home_adv_yards_per_play', 'away_adv_yards_per_play',
            'home_adv_yards_per_pass_attempt', 'away_adv_yards_per_pass_attempt',
            'home_adv_yards_per_rush_attempt', 'away_adv_yards_per_rush_attempt'
        ],
        'defensive_stats': [
            'home_yards_allowed', 'away_yards_allowed',
            'home_points_allowed', 'away_points_allowed'
        ],
        'situational_efficiency': [
            'home_third_down_pct', 'away_third_down_pct',
            'home_red_zone_pct', 'away_red_zone_pct'
        ],
        'qb_performance': [
            'home_qb_rating', 'away_qb_rating'
        ],
        'turnovers': [
            'home_turnover_differential', 'away_turnover_differential'
        ],
        'momentum': [
            'home_adv_points_trend', 'away_adv_points_trend'
        ],
        'game_situation': [
            'divisional_game', 'conference_game', 'prime_time'
        ],
        'injuries': [
            'home_qb_out', 'away_qb_out',
            'home_total_impact', 'away_total_impact',
            'home_offensive_impact', 'away_offensive_impact',
            'home_defensive_impact', 'away_defensive_impact',
            'home_injury_score', 'away_injury_score', 'injury_differential'  # Real-time injury scores
        ],
        'stadium_environment': [
            'is_dome', 'is_outdoor', 'is_retractable',
            'altitude_factor', 'scoring_factor', 'home_field_advantage_points',
            'passing_factor', 'rushing_factor'
        ],
        'weather': [
            'temperature', 'wind_speed', 'precipitation', 'is_bad_weather'
        ]
    }

    # Flatten all features
    all_features = []
    for group_name, features in feature_groups.items():
        all_features.extend(features)

    # Check which features exist in the dataset
    available_features = [f for f in all_features if f in df.columns]
    missing_features = set(all_features) - set(available_features)

    if missing_features:
        logger.warning(f"Missing {len(missing_features)} features: {list(missing_features)[:5]}...")

    logger.success(f"Selected {len(available_features)} features across {len(feature_groups)} categories")

    # Log feature counts by category
    for group_name, features in feature_groups.items():
        available_in_group = [f for f in features if f in df.columns]
        logger.info(f"  {group_name}: {len(available_in_group)}/{len(features)} features")

    return available_features


def preprocess_data(df, features):
    """
    Preprocess the data for model training.

    - Fill NaN values
    - Replace infinities
    - Create train/test split based on time

    Args:
        df: DataFrame with target and features
        features: List of feature column names

    Returns:
        X_train, X_test, y_train, y_test, train_df, test_df
    """
    logger.info("Preprocessing data...")

    # Prepare feature matrix and target
    X = df[features].copy()
    y = df['cover_spread'].copy()

    # Fill NaN and handle infinities
    X = X.fillna(0).replace([np.inf, -np.inf], 0)

    # Time-based split (80/20)
    df_sorted = df.sort_values('game_date')
    split_idx = int(len(df_sorted) * 0.8)

    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]

    X_train = train_df[features].fillna(0).replace([np.inf, -np.inf], 0)
    X_test = test_df[features].fillna(0).replace([np.inf, -np.inf], 0)
    y_train = train_df['cover_spread']
    y_test = test_df['cover_spread']

    logger.info(f"Training set: {len(X_train)} games ({train_df['game_date'].min()} to {train_df['game_date'].max()})")
    logger.info(f"Test set: {len(X_test)} games ({test_df['game_date'].min()} to {test_df['game_date'].max()})")
    logger.info(f"Training cover rate: {y_train.mean():.2%}")
    logger.info(f"Test cover rate: {y_test.mean():.2%}")

    logger.success("Data preprocessed")

    return X_train, X_test, y_train, y_test, train_df, test_df


def train_model(X_train, y_train, use_calibration=True, use_grid_search=False):
    """
    Train the XGBoost spread prediction model.

    Args:
        X_train: Training features
        y_train: Training target
        use_calibration: Whether to calibrate probabilities
        use_grid_search: Whether to perform hyperparameter tuning

    Returns:
        Trained model
    """
    logger.info("Training spread prediction model...")

    if use_grid_search:
        logger.info("Performing hyperparameter grid search...")

        param_grid = {
            'n_estimators': [100, 150, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.03, 0.05, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }

        base_model = XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )

        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best cross-validation ROC-AUC: {grid_search.best_score_:.4f}")

        model = grid_search.best_estimator_
    else:
        # Use tuned hyperparameters
        model = XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=3,
            gamma=0.1,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )

        model.fit(X_train, y_train)

    # Calibrate probabilities for better confidence estimates
    if use_calibration:
        logger.info("Calibrating probabilities...")
        model = CalibratedClassifierCV(model, method='isotonic', cv=3)
        model.fit(X_train, y_train)
        logger.success("Model calibrated")

    logger.success("Model training complete")

    return model


def evaluate_model(model, X_train, X_test, y_train, y_test, features):
    """
    Evaluate the trained model on test data.

    Args:
        model: Trained model
        X_train, X_test: Feature matrices
        y_train, y_test: Target arrays
        features: List of feature names

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model performance...")

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        'train_accuracy': accuracy_score(y_train, y_train_pred),
        'test_accuracy': accuracy_score(y_test, y_test_pred),
        'precision': precision_score(y_test, y_test_pred),
        'recall': recall_score(y_test, y_test_pred),
        'f1_score': f1_score(y_test, y_test_pred),
        'roc_auc': roc_auc_score(y_test, y_test_proba),
        'conf_matrix': confusion_matrix(y_test, y_test_pred).tolist()
    }

    # Display results
    print("\n" + "=" * 80)
    print("SPREAD PREDICTION MODEL EVALUATION")
    print("=" * 80)
    print(f"\nTraining Accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test Accuracy:     {metrics['test_accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall:            {metrics['recall']:.4f}")
    print(f"F1 Score:          {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")

    print("\nConfusion Matrix:")
    print("                Predicted: No Cover  Predicted: Cover")
    print(f"Actual: No Cover    {metrics['conf_matrix'][0][0]:6d}          {metrics['conf_matrix'][0][1]:6d}")
    print(f"Actual: Cover       {metrics['conf_matrix'][1][0]:6d}          {metrics['conf_matrix'][1][1]:6d}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred,
                                target_names=['No Cover', 'Cover']))

    # Feature importance (for non-calibrated models)
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    elif hasattr(model, 'base_estimator'):
        # For calibrated models
        if hasattr(model.base_estimator, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': features,
                'importance': model.base_estimator.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            importance_df = None
    else:
        importance_df = None

    if importance_df is not None:
        print("\nTop 20 Features by Importance:")
        print(importance_df.head(20).to_string(index=False))
        metrics['feature_importance'] = importance_df.to_dict('records')

    # Calibration analysis
    print("\nCalibration Analysis:")
    prob_true, prob_pred = calibration_curve(y_test, y_test_proba, n_bins=10)
    print("  Bin    Predicted    Actual")
    for i, (pred, true) in enumerate(zip(prob_pred, prob_true)):
        print(f"  {i+1:2d}     {pred:.3f}       {true:.3f}")

    print("=" * 80 + "\n")

    logger.success("Evaluation complete")

    return metrics


def save_model(model, features, metrics, model_path='models/spread_predictor_model.pkl',
               metrics_path='models/spread_model_metrics.json'):
    """
    Save the trained model and its metrics.

    Args:
        model: Trained model
        features: List of feature names
        metrics: Dictionary of evaluation metrics
        model_path: Path to save the model
        metrics_path: Path to save metrics JSON
    """
    logger.info("Saving model and metrics...")

    # Create models directory if needed
    os.makedirs('models', exist_ok=True)

    # Save model
    model_data = {
        'model': model,
        'features': features,
        'trained_at': datetime.now().isoformat()
    }
    joblib.dump(model_data, model_path)
    logger.success(f"Model saved to {model_path}")

    # Save metrics
    metrics_save = metrics.copy()
    metrics_save['timestamp'] = datetime.now().isoformat()
    metrics_save['model_type'] = 'XGBoost Spread Predictor'

    # Convert numpy types to Python types for JSON serialization
    for key, value in metrics_save.items():
        if isinstance(value, (np.integer, np.floating)):
            metrics_save[key] = float(value)

    with open(metrics_path, 'w') as f:
        json.dump(metrics_save, f, indent=2)
    logger.success(f"Metrics saved to {metrics_path}")


def predict_spreads(model, features, df, output_path='spread_predictions.csv'):
    """
    Generate spread predictions for all games.

    Args:
        model: Trained model
        features: List of feature names
        df: DataFrame with games to predict
        output_path: Path to save predictions CSV

    Returns:
        DataFrame with predictions
    """
    logger.info("Generating spread predictions...")

    # Prepare features
    X = df[features].fillna(0).replace([np.inf, -np.inf], 0)

    # Make predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    # Create output DataFrame
    results = pd.DataFrame({
        'game_id': df['game_id'],
        'season': df['season'],
        'week': df['week'],
        'game_date': df['game_date'],
        'home_team': df['home_team'],
        'away_team': df['away_team'],
        'spread': df['home_spread'],
        'predicted_cover': predictions,
        'prob_home_covers': probabilities[:, 1],
        'prob_away_covers': probabilities[:, 0],
        'confidence_level': np.maximum(probabilities[:, 0], probabilities[:, 1])
    })

    # Add actual results if available
    if 'cover_spread' in df.columns:
        results['actual_cover'] = df['cover_spread']
        results['correct'] = (results['predicted_cover'] == results['actual_cover']).astype(int)

    # Save to CSV
    results.to_csv(output_path, index=False)
    logger.success(f"Predictions saved to {output_path}")

    # Display summary
    print(f"\nPrediction Summary:")
    print(f"Total predictions: {len(results)}")
    print(f"Home covers predicted: {predictions.sum()} ({predictions.mean():.1%})")
    print(f"Away covers predicted: {len(predictions) - predictions.sum()} ({(1-predictions.mean()):.1%})")
    print(f"Average confidence: {results['confidence_level'].mean():.1%}")

    if 'correct' in results.columns:
        accuracy = results['correct'].mean()
        print(f"Prediction accuracy: {accuracy:.1%}")

    return results


def main(predict_only=False, use_cv=False, use_grid_search=False):
    """Main training and evaluation pipeline."""
    logger.info("=" * 60)
    logger.info("NFL SPREAD PREDICTION MODEL")
    logger.info("=" * 60)

    # Load data
    df = load_data()

    # Enrich with real-time injury scores
    df = enrich_with_injury_scores(df)

    # Create target variable
    df = create_target_variable(df)

    # Select features
    features = select_features(df)

    # Preprocess data
    X_train, X_test, y_train, y_test, train_df, test_df = preprocess_data(df, features)

    if predict_only:
        # Load existing model
        logger.info("Loading existing model...")
        model_data = joblib.load('models/spread_predictor_model.pkl')
        model = model_data['model']
        features = model_data['features']
        logger.success("Model loaded")
    else:
        # Train model
        model = train_model(X_train, y_train, use_calibration=True, use_grid_search=use_grid_search)

        # Evaluate model
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, features)

        # Save model
        save_model(model, features, metrics)

    # Generate predictions for all data
    predictions = predict_spreads(model, features, df)

    # Cross-validation if requested
    if use_cv:
        logger.info("Running cross-validation...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        logger.info(f"Cross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    logger.info("=" * 60)
    logger.info("SPREAD PREDICTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='NFL Spread Prediction Model')
    parser.add_argument('--predict-only', action='store_true',
                       help='Use existing model for predictions without retraining')
    parser.add_argument('--cv', action='store_true',
                       help='Run cross-validation')
    parser.add_argument('--grid-search', action='store_true',
                       help='Perform hyperparameter grid search')

    args = parser.parse_args()

    main(predict_only=args.predict_only, use_cv=args.cv, use_grid_search=args.grid_search)
