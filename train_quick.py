"""
Quick training script for enhanced model - XGBoost only.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib
from loguru import logger

# Import injury scoring module
try:
    from injury_scoring import calculate_team_injury_scores, get_team_injury_score
    INJURY_SCORES_AVAILABLE = True
except ImportError:
    INJURY_SCORES_AVAILABLE = False

logger.info("Loading enhanced dataset...")
df = pd.read_csv('nfl_enhanced_dataset.csv')
df = df[df['is_finished'] == True].copy()

logger.info(f"Loaded {len(df)} finished games")

# Add real-time injury scores if available
if INJURY_SCORES_AVAILABLE and 'home_team' in df.columns and 'away_team' in df.columns:
    logger.info("Enriching dataset with injury scores...")
    try:
        injury_scores = calculate_team_injury_scores()
        df['home_injury_score'] = df['home_team'].apply(
            lambda team: get_team_injury_score(team, injury_scores) if pd.notna(team) else 0.0
        )
        df['away_injury_score'] = df['away_team'].apply(
            lambda team: get_team_injury_score(team, injury_scores) if pd.notna(team) else 0.0
        )
        df['injury_differential'] = df['home_injury_score'] - df['away_injury_score']
        logger.success("Injury scores added to dataset")
    except Exception as e:
        logger.warning(f"Could not add injury scores: {e}")
        df['home_injury_score'] = 0.0
        df['away_injury_score'] = 0.0
        df['injury_differential'] = 0.0
else:
    df['home_injury_score'] = 0.0
    df['away_injury_score'] = 0.0
    df['injury_differential'] = 0.0

# Define features
features = [
    'home_elo', 'away_elo', 'elo_diff', 'home_spread',
    'home_wins', 'away_wins', 'home_losses', 'away_losses',
    'home_home_wins', 'home_home_losses', 'away_away_wins', 'away_away_losses',
    'home_days_rest', 'away_days_rest',
    'home_last_3_win_pct', 'away_last_3_win_pct',
    'home_avg_margin', 'away_avg_margin',
    'home_adv_yards_per_play', 'away_adv_yards_per_play',
    'home_adv_yards_per_pass_attempt', 'away_adv_yards_per_pass_attempt',
    'home_adv_yards_per_rush_attempt', 'away_adv_yards_per_rush_attempt',
    'home_yards_allowed', 'away_yards_allowed',
    'home_points_allowed', 'away_points_allowed',
    'home_third_down_pct', 'away_third_down_pct',
    'home_red_zone_pct', 'away_red_zone_pct',
    'home_qb_rating', 'away_qb_rating',
    'home_turnover_differential', 'away_turnover_differential',
    'home_adv_points_trend', 'away_adv_points_trend',
    'divisional_game', 'conference_game', 'prime_time',
    # Injury features (database)
    'home_qb_out', 'away_qb_out',
    'home_total_impact', 'away_total_impact',
    'home_offensive_impact', 'away_offensive_impact',
    'home_defensive_impact', 'away_defensive_impact',
    # Real-time injury scores
    'home_injury_score', 'away_injury_score', 'injury_differential',
    # Stadium and weather features
    'is_dome', 'is_outdoor', 'is_retractable',
    'altitude_factor', 'scoring_factor', 'home_field_advantage_points',
    'passing_factor', 'rushing_factor',
    'temperature', 'wind_speed', 'precipitation', 'is_bad_weather',
]

# Filter to available features
available = [f for f in features if f in df.columns]
logger.info(f"Using {len(available)} features")

X = df[available].fillna(0).replace([np.inf, -np.inf], 0)
y = df['home_win']

# Time-based split
df_sorted = df.sort_values('game_date')
split_idx = int(len(df_sorted) * 0.8)
train_df = df_sorted.iloc[:split_idx]
test_df = df_sorted.iloc[split_idx:]

X_train = train_df[available].fillna(0).replace([np.inf, -np.inf], 0)
X_test = test_df[available].fillna(0).replace([np.inf, -np.inf], 0)
y_train = train_df['home_win']
y_test = test_df['home_win']

logger.info(f"Train: {len(X_train)} games, Test: {len(X_test)} games")

# Train XGBoost
logger.info("Training XGBoost...")
model = XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.05,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
train_acc = model.score(X_train, y_train)
test_acc = accuracy_score(y_test, y_pred)

logger.info(f"\nTrain Accuracy: {train_acc:.4f}")
logger.info(f"Test Accuracy:  {test_acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))

# Feature importance
importance_df = pd.DataFrame({
    'feature': available,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Features:")
print(importance_df.head(15))

# Save model
joblib.dump(model, 'models/best_model_Enhanced.pkl')
logger.success("Model saved as: models/best_model_Enhanced.pkl")

importance_df.to_csv('feature_importance_enhanced.csv', index=False)
logger.success("Feature importance saved")

# Track model version
try:
    import sys
    sys.path.insert(0, '.')
    from src.utils.model_versioning import track_model_performance

    version = track_model_performance(
        train_acc=train_acc,
        test_acc=test_acc,
        features_used=len(available),
        training_samples=len(X_train),
        notes=f"Weekly update - {len(df)} total games, {df['season'].max()} latest season"
    )
    logger.success(f"Model version {version} tracked")
except Exception as e:
    logger.warning(f"Could not track version: {e}")
