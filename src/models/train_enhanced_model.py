"""
Train enhanced NFL prediction model with all new features.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib
from loguru import logger
import warnings
warnings.filterwarnings('ignore')


def load_and_prepare_data():
    """Load enhanced dataset and prepare for training."""
    logger.info("Loading enhanced dataset...")

    df = pd.read_csv('nfl_enhanced_dataset.csv')

    # Filter to finished games only
    df = df[df['is_finished'] == True].copy()

    logger.info(f"Loaded {len(df)} finished games")

    # Define comprehensive feature set
    feature_columns = [
        # ELO ratings
        'home_elo', 'away_elo', 'elo_diff',

        # Spread
        'home_spread',

        # Basic records
        'home_wins', 'away_wins',
        'home_losses', 'away_losses',

        # Home/Away splits
        'home_home_wins', 'home_home_losses',
        'home_away_wins', 'home_away_losses',
        'away_home_wins', 'away_home_losses',
        'away_away_wins', 'away_away_losses',

        # Days rest
        'home_days_rest', 'away_days_rest',

        # Recent performance (last 3 games)
        'home_last_3_win_pct', 'away_last_3_win_pct',
        'home_last_3_wins', 'away_last_3_wins',
        'home_avg_margin', 'away_avg_margin',

        # Advanced offensive stats
        'home_adv_yards_per_play', 'away_adv_yards_per_play',
        'home_adv_yards_per_pass_attempt', 'away_adv_yards_per_pass_attempt',
        'home_adv_yards_per_rush_attempt', 'away_adv_yards_per_rush_attempt',

        # Defensive stats
        'home_yards_allowed', 'away_yards_allowed',
        'home_passing_yards_allowed', 'away_passing_yards_allowed',
        'home_rushing_yards_allowed', 'away_rushing_yards_allowed',
        'home_points_allowed', 'away_points_allowed',

        # Home/Away scoring
        'home_points_scored_home', 'away_points_scored_away',
        'home_points_allowed_home', 'away_points_allowed_away',

        # Efficiency stats
        'home_third_down_pct', 'away_third_down_pct',
        'home_third_down_defense_pct', 'away_third_down_defense_pct',
        'home_red_zone_pct', 'away_red_zone_pct',

        # QB stats
        'home_qb_rating', 'away_qb_rating',
        'home_qb_completion_pct', 'away_qb_completion_pct',
        'home_qb_touchdowns', 'away_qb_touchdowns',
        'home_qb_interceptions', 'away_qb_interceptions',

        # Turnover differential
        'home_turnover_differential', 'away_turnover_differential',
        'home_turnovers', 'away_turnovers',
        'home_turnovers_forced', 'away_turnovers_forced',
        'home_interceptions', 'away_interceptions',

        # Rolling averages
        'home_adv_rolling_avg_points_scored', 'away_adv_rolling_avg_points_scored',
        'home_adv_rolling_avg_points_allowed', 'away_adv_rolling_avg_points_allowed',
        'home_adv_rolling_5game_points_scored', 'away_adv_rolling_5game_points_scored',
        'home_adv_rolling_5game_points_allowed', 'away_adv_rolling_5game_points_allowed',

        # Trends
        'home_adv_points_trend', 'away_adv_points_trend',

        # Situational
        'divisional_game', 'conference_game', 'prime_time',
    ]

    # Check which features are available
    available_features = [f for f in feature_columns if f in df.columns]
    missing_features = [f for f in feature_columns if f not in df.columns]

    if missing_features:
        logger.warning(f"Missing {len(missing_features)} features: {missing_features[:5]}...")

    logger.info(f"Using {len(available_features)} features for training")

    # Prepare features and target
    X = df[available_features].copy()
    y = df['home_win'].copy()

    # Fill missing values with 0 (for new teams or early season games)
    X = X.fillna(0)

    # Replace inf values
    X = X.replace([np.inf, -np.inf], 0)

    logger.success(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} features")

    return X, y, available_features, df


def train_models(X_train, X_test, y_train, y_test, feature_names):
    """Train multiple models and compare performance."""
    logger.info("Training models...")

    models = {
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
    }

    results = {}

    for name, model in models.items():
        logger.info(f"\nTraining {name}...")

        # Train
        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # Scores
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

        results[name] = {
            'model': model,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_test_pred
        }

        logger.info(f"{name} Results:")
        logger.info(f"  Train Accuracy: {train_acc:.4f}")
        logger.info(f"  Test Accuracy:  {test_acc:.4f}")
        logger.info(f"  CV Mean:        {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return results


def analyze_best_model(best_model_name, results, X_test, y_test, feature_names):
    """Detailed analysis of the best performing model."""
    logger.info(f"\n{'='*60}")
    logger.info(f"BEST MODEL: {best_model_name}")
    logger.info(f"{'='*60}")

    model = results[best_model_name]['model']
    y_pred = results[best_model_name]['predictions']

    # Classification report
    logger.info("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info("\nConfusion Matrix:")
    logger.info(f"              Predicted Away  Predicted Home")
    logger.info(f"Actual Away:       {cm[0][0]:4d}           {cm[0][1]:4d}")
    logger.info(f"Actual Home:       {cm[1][0]:4d}           {cm[1][1]:4d}")

    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        logger.info("\nTop 20 Most Important Features:")
        for idx, row in importance_df.head(20).iterrows():
            logger.info(f"  {row['feature']:40s} {row['importance']:.4f}")

        # Save full feature importance
        importance_df.to_csv('feature_importance.csv', index=False)
        logger.success("Feature importance saved to: feature_importance.csv")

        return importance_df

    return None


def save_best_model(best_model_name, results):
    """Save the best performing model."""
    logger.info(f"\nSaving {best_model_name} model...")

    model = results[best_model_name]['model']

    # Save model
    model_file = f'models/enhanced_model_{best_model_name.replace(" ", "_")}.pkl'
    joblib.dump(model, model_file)
    logger.success(f"Model saved as: {model_file}")

    # Also save as default best model
    joblib.dump(model, 'models/best_model_Enhanced.pkl')
    logger.success(f"Model also saved as: models/best_model_Enhanced.pkl")

    return model_file


def main():
    """Main training pipeline."""
    logger.info("="*60)
    logger.info("ENHANCED NFL PREDICTION MODEL TRAINING")
    logger.info("="*60)

    # Load and prepare data
    X, y, feature_names, df = load_and_prepare_data()

    # Split data - use time-based split for more realistic evaluation
    # Sort by date first
    df_sorted = df.sort_values('game_date')
    split_idx = int(len(df_sorted) * 0.8)

    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]

    X_train = train_df[feature_names].fillna(0).replace([np.inf, -np.inf], 0)
    X_test = test_df[feature_names].fillna(0).replace([np.inf, -np.inf], 0)
    y_train = train_df['home_win']
    y_test = test_df['home_win']

    logger.info(f"\nTrain set: {len(X_train)} games ({train_df['game_date'].min()} to {train_df['game_date'].max()})")
    logger.info(f"Test set:  {len(X_test)} games ({test_df['game_date'].min()} to {test_df['game_date'].max()})")

    # Train models
    results = train_models(X_train, X_test, y_train, y_test, feature_names)

    # Find best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_acc'])

    # Analyze best model
    importance_df = analyze_best_model(best_model_name, results, X_test, y_test, feature_names)

    # Save best model
    model_file = save_best_model(best_model_name, results)

    # Summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING SUMMARY")
    logger.info("="*60)
    logger.info(f"Best Model: {best_model_name}")
    logger.info(f"Test Accuracy: {results[best_model_name]['test_acc']:.4f}")
    logger.info(f"CV Score: {results[best_model_name]['cv_mean']:.4f} (+/- {results[best_model_name]['cv_std']:.4f})")
    logger.info(f"Features Used: {len(feature_names)}")
    logger.info(f"Training Samples: {len(X_train)}")
    logger.info(f"Test Samples: {len(X_test)}")
    logger.info(f"Model Saved: {model_file}")
    logger.info("="*60)

    return results, best_model_name, importance_df


if __name__ == "__main__":
    results, best_model, importance = main()
