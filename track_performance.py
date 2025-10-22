"""
Performance Tracker for NFL Predictions

Evaluates prediction accuracy by comparing predictions against actual game results.
Tracks overall accuracy, confidence calibration, and performance by week/season.
"""
import sys
import os

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, Prediction, ModelPerformance
from loguru import logger
import subprocess
import warnings
warnings.filterwarnings('ignore')


def get_predictions_with_results(db: Session, season=None):
    """Get all predictions with their actual game results."""
    logger.info(f"Loading predictions with game results{f' for season {season}' if season else ''}...")

    # Query predictions with finished games
    from sqlalchemy.orm import aliased
    HomeTeam = aliased(Team)
    AwayTeam = aliased(Team)

    query = db.query(Prediction, Game, HomeTeam, AwayTeam).join(
        Game, Prediction.game_id == Game.id
    ).join(
        HomeTeam, Game.home_team_id == HomeTeam.id
    ).join(
        AwayTeam, Game.away_team_id == AwayTeam.id
    ).filter(
        Game.is_finished == True,
        Game.home_score.isnot(None),
        Game.away_score.isnot(None)
    )

    # Filter by season if specified
    if season is not None:
        query = query.filter(Game.season == season)

    predictions = query.all()

    data = []
    for pred, game, home_team, away_team in predictions:
        # Determine actual winner
        if game.home_score > game.away_score:
            actual_winner = 'home'
        elif game.away_score > game.home_score:
            actual_winner = 'away'
        else:
            actual_winner = 'tie'

        # Determine predicted winner
        if pred.win_probability is not None and pred.win_probability > 0.5:
            predicted_winner = 'home'
            prediction_confidence = pred.win_probability
        else:
            predicted_winner = 'away'
            prediction_confidence = 1.0 - (pred.win_probability or 0.5)

        # Check if prediction was correct
        is_correct = (predicted_winner == actual_winner) if actual_winner != 'tie' else False

        data.append({
            'prediction_id': pred.id,
            'game_id': game.game_id,
            'season': game.season,
            'week': game.week,
            'game_date': game.game_date,
            'home_team': home_team.team_abbr,
            'away_team': away_team.team_abbr,
            'home_score': game.home_score,
            'away_score': game.away_score,
            'actual_winner': actual_winner,
            'predicted_winner': predicted_winner,
            'win_probability': pred.win_probability,
            'confidence': prediction_confidence,
            'is_correct': is_correct,
            'predicted_home_score': pred.predicted_home_score,
            'predicted_away_score': pred.predicted_away_score,
            'model_version': pred.model_version,
            'predicted_at': pred.predicted_at,
        })

        # Update the prediction record with correctness
        pred.is_correct = is_correct

    db.commit()

    df = pd.DataFrame(data)
    logger.success(f"Loaded {len(df)} predictions with results")
    return df


def calculate_overall_metrics(df):
    """Calculate overall performance metrics."""
    logger.info("Calculating overall metrics...")

    # Exclude ties from accuracy calculation
    df_no_ties = df[df['actual_winner'] != 'tie'].copy()

    total_predictions = len(df_no_ties)
    correct_predictions = df_no_ties['is_correct'].sum()
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0

    # Confidence-based metrics
    avg_confidence = df_no_ties['confidence'].mean()
    avg_confidence_correct = df_no_ties[df_no_ties['is_correct']]['confidence'].mean()
    avg_confidence_wrong = df_no_ties[~df_no_ties['is_correct']]['confidence'].mean()

    # High confidence predictions (>70%)
    high_conf = df_no_ties[df_no_ties['confidence'] > 0.7]
    high_conf_accuracy = high_conf['is_correct'].mean() if len(high_conf) > 0 else 0

    # Low confidence predictions (50-60%)
    low_conf = df_no_ties[(df_no_ties['confidence'] >= 0.5) & (df_no_ties['confidence'] <= 0.6)]
    low_conf_accuracy = low_conf['is_correct'].mean() if len(low_conf) > 0 else 0

    # Score prediction metrics (MAE)
    df_no_ties['home_score_error'] = abs(df_no_ties['predicted_home_score'] - df_no_ties['home_score'])
    df_no_ties['away_score_error'] = abs(df_no_ties['predicted_away_score'] - df_no_ties['away_score'])

    home_mae = df_no_ties['home_score_error'].mean()
    away_mae = df_no_ties['away_score_error'].mean()
    overall_mae = (home_mae + away_mae) / 2

    metrics = {
        'total_predictions': total_predictions,
        'correct_predictions': correct_predictions,
        'accuracy': accuracy,
        'avg_confidence': avg_confidence,
        'avg_confidence_correct': avg_confidence_correct,
        'avg_confidence_wrong': avg_confidence_wrong,
        'high_conf_count': len(high_conf),
        'high_conf_accuracy': high_conf_accuracy,
        'low_conf_count': len(low_conf),
        'low_conf_accuracy': low_conf_accuracy,
        'home_score_mae': home_mae,
        'away_score_mae': away_mae,
        'overall_score_mae': overall_mae,
    }

    logger.success("Overall metrics calculated")
    return metrics


def calculate_weekly_performance(df):
    """Calculate performance by week."""
    logger.info("Calculating weekly performance...")

    df_no_ties = df[df['actual_winner'] != 'tie'].copy()

    weekly = df_no_ties.groupby(['season', 'week']).agg({
        'is_correct': ['sum', 'count', 'mean'],
        'confidence': 'mean',
    }).reset_index()

    weekly.columns = ['season', 'week', 'correct', 'total', 'accuracy', 'avg_confidence']
    weekly = weekly.sort_values(['season', 'week'])

    logger.success(f"Calculated performance for {len(weekly)} weeks")
    return weekly


def calculate_confidence_calibration(df):
    """Analyze if confidence levels match actual accuracy."""
    logger.info("Calculating confidence calibration...")

    df_no_ties = df[df['actual_winner'] != 'tie'].copy()

    # Create confidence bins
    bins = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    df_no_ties['confidence_bin'] = pd.cut(df_no_ties['confidence'], bins=bins)

    calibration = df_no_ties.groupby('confidence_bin').agg({
        'is_correct': ['mean', 'count'],
        'confidence': 'mean'
    }).reset_index()

    calibration.columns = ['confidence_bin', 'actual_accuracy', 'count', 'avg_confidence']

    logger.success("Confidence calibration calculated")
    return calibration


def analyze_by_favorites(df):
    """Analyze performance on favorites vs underdogs."""
    logger.info("Analyzing favorites vs underdogs...")

    df_no_ties = df[df['actual_winner'] != 'tie'].copy()

    # Favorites are teams with >55% win probability
    df_no_ties['is_favorite_home'] = df_no_ties['win_probability'] > 0.55
    df_no_ties['is_favorite_away'] = df_no_ties['win_probability'] < 0.45

    # When we predict home team (favorite)
    fav_home = df_no_ties[df_no_ties['is_favorite_home']]
    fav_home_acc = fav_home['is_correct'].mean() if len(fav_home) > 0 else 0

    # When we predict away team (favorite)
    fav_away = df_no_ties[df_no_ties['is_favorite_away']]
    fav_away_acc = fav_away['is_correct'].mean() if len(fav_away) > 0 else 0

    # Close games (45-55% probability)
    close_games = df_no_ties[(df_no_ties['win_probability'] >= 0.45) & (df_no_ties['win_probability'] <= 0.55)]
    close_games_acc = close_games['is_correct'].mean() if len(close_games) > 0 else 0

    favorites_analysis = {
        'favorites_home_count': len(fav_home),
        'favorites_home_accuracy': fav_home_acc,
        'favorites_away_count': len(fav_away),
        'favorites_away_accuracy': fav_away_acc,
        'close_games_count': len(close_games),
        'close_games_accuracy': close_games_acc,
    }

    logger.success("Favorites analysis complete")
    return favorites_analysis


def save_performance_to_db(db: Session, metrics, model_version="XGBoost_v1"):
    """Save overall performance metrics to database."""
    logger.info("Saving performance to database...")

    # Get latest season/week from predictions
    latest = db.query(Game).filter(Game.is_finished == True).order_by(Game.game_date.desc()).first()

    if not latest:
        logger.warning("No finished games found, skipping DB save")
        return

    # Check if record exists
    existing = db.query(ModelPerformance).filter(
        ModelPerformance.model_version == model_version,
        ModelPerformance.season == latest.season,
        ModelPerformance.week.is_(None)  # Overall performance (no specific week)
    ).first()

    if existing:
        # Update existing record
        existing.accuracy = float(metrics['accuracy'])
        existing.total_predictions = int(metrics['total_predictions'])
        existing.correct_predictions = int(metrics['correct_predictions'])
        existing.mean_absolute_error = float(metrics['overall_score_mae'])
        existing.metrics = {
            'avg_confidence': float(metrics['avg_confidence']),
            'avg_confidence_correct': float(metrics['avg_confidence_correct']),
            'avg_confidence_wrong': float(metrics['avg_confidence_wrong']),
            'high_conf_accuracy': float(metrics['high_conf_accuracy']),
            'low_conf_accuracy': float(metrics['low_conf_accuracy']),
        }
        existing.evaluated_at = datetime.now()
    else:
        # Create new record
        perf = ModelPerformance(
            model_version=model_version,
            season=int(latest.season),
            week=None,  # Overall performance
            accuracy=float(metrics['accuracy']),
            total_predictions=int(metrics['total_predictions']),
            correct_predictions=int(metrics['correct_predictions']),
            mean_absolute_error=float(metrics['overall_score_mae']),
            metrics={
                'avg_confidence': float(metrics['avg_confidence']),
                'avg_confidence_correct': float(metrics['avg_confidence_correct']),
                'avg_confidence_wrong': float(metrics['avg_confidence_wrong']),
                'high_conf_accuracy': float(metrics['high_conf_accuracy']),
                'low_conf_accuracy': float(metrics['low_conf_accuracy']),
            },
            evaluated_at=datetime.now()
        )
        db.add(perf)

    db.commit()
    logger.success("Performance saved to database")


def display_match_results(df):
    """Display individual match results with predictions."""
    print("\n" + "=" * 80)
    print("MATCH-BY-MATCH RESULTS")
    print("=" * 80)
    print(f"{'Date':<12} {'Matchup':<20} {'Score':<10} {'Predicted':<12} {'Result':<8} {'Status'}")
    print("-" * 80)

    # Sort by date
    df_sorted = df.sort_values('game_date')

    for _, row in df_sorted.iterrows():
        date_str = row['game_date'].strftime('%m/%d') if hasattr(row['game_date'], 'strftime') else str(row['game_date'])[:10]
        matchup = f"{row['away_team']}@{row['home_team']}"
        score = f"{row['away_score']}-{row['home_score']}"

        # Determine predicted winner
        if row['predicted_winner'] == 'home':
            predicted = row['home_team']
        else:
            predicted = row['away_team']

        # Determine actual winner
        if row['actual_winner'] == 'home':
            actual = row['home_team']
        elif row['actual_winner'] == 'away':
            actual = row['away_team']
        else:
            actual = 'TIE'

        # Format confidence
        confidence = f"{row['confidence']:.1%}"

        # Status indicator with colored emoji
        if row['is_correct']:
            indicator = "✅"  # Green checkmark
        else:
            indicator = "❌"  # Red X

        print(f"{date_str:<12} {matchup:<20} {score:<10} {predicted:<12} {confidence:<8} {indicator}")

    print("=" * 80)


def display_report(metrics, weekly, calibration, favorites, df):
    """Display comprehensive performance report."""
    print("\n" + "=" * 80)
    print("NFL PREDICTION PERFORMANCE REPORT")
    print("=" * 80)

    # Match results first
    display_match_results(df)

    # Overall Performance
    print("\nOVERALL PERFORMANCE")
    print("-" * 80)
    print(f"Total Predictions: {metrics['total_predictions']}")
    print(f"Correct Predictions: {metrics['correct_predictions']}")
    print(f"Overall Accuracy: {metrics['accuracy']:.2%}")
    print(f"Average Confidence: {metrics['avg_confidence']:.2%}")

    # Confidence Analysis
    print("\nCONFIDENCE ANALYSIS")
    print("-" * 80)
    print(f"Avg Confidence (Correct): {metrics['avg_confidence_correct']:.2%}")
    print(f"Avg Confidence (Wrong):   {metrics['avg_confidence_wrong']:.2%}")
    print(f"\nHigh Confidence (>70%): {metrics['high_conf_count']} predictions, {metrics['high_conf_accuracy']:.2%} accuracy")
    print(f"Low Confidence (50-60%): {metrics['low_conf_count']} predictions, {metrics['low_conf_accuracy']:.2%} accuracy")

    # Score Predictions
    print("\nSCORE PREDICTION ACCURACY")
    print("-" * 80)
    print(f"Home Team MAE: {metrics['home_score_mae']:.2f} points")
    print(f"Away Team MAE: {metrics['away_score_mae']:.2f} points")
    print(f"Overall MAE:   {metrics['overall_score_mae']:.2f} points")

    # Favorites Analysis
    print("\nFAVORITES vs UNDERDOGS")
    print("-" * 80)
    print(f"Home Favorites (>55%): {favorites['favorites_home_count']} predictions, {favorites['favorites_home_accuracy']:.2%} accuracy")
    print(f"Away Favorites (>55%): {favorites['favorites_away_count']} predictions, {favorites['favorites_away_accuracy']:.2%} accuracy")
    print(f"Close Games (45-55%):  {favorites['close_games_count']} predictions, {favorites['close_games_accuracy']:.2%} accuracy")

    # Confidence Calibration
    print("\nCONFIDENCE CALIBRATION")
    print("-" * 80)
    print(f"{'Confidence Range':<20} {'Predictions':<15} {'Actual Accuracy':<20} {'Avg Confidence':<15}")
    print("-" * 80)
    for _, row in calibration.iterrows():
        if row['count'] > 0:
            print(f"{str(row['confidence_bin']):<20} {int(row['count']):<15} {row['actual_accuracy']:<20.2%} {row['avg_confidence']:<15.2%}")

    # Recent Performance (Last 5 weeks)
    print("\nRECENT WEEKLY PERFORMANCE (Last 10 weeks)")
    print("-" * 80)
    print(f"{'Season':<10} {'Week':<10} {'Correct':<15} {'Total':<15} {'Accuracy':<15}")
    print("-" * 80)
    for _, row in weekly.tail(10).iterrows():
        print(f"{int(row['season']):<10} {int(row['week']):<10} {int(row['correct']):<15} {int(row['total']):<15} {row['accuracy']:<15.2%}")

    print("\n" + "=" * 80)


def export_results(df, weekly, output_dir='performance_reports'):
    """Export detailed results to CSV files."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Export all predictions with results
    predictions_file = f"{output_dir}/predictions_results_{timestamp}.csv"
    df.to_csv(predictions_file, index=False)
    logger.success(f"Saved detailed predictions to {predictions_file}")

    # Export weekly performance
    weekly_file = f"{output_dir}/weekly_performance_{timestamp}.csv"
    weekly.to_csv(weekly_file, index=False)
    logger.success(f"Saved weekly performance to {weekly_file}")


def update_game_scores(season=None):
    """Update game scores by running the data collection script."""
    logger.info("Updating game scores from NFL data source...")

    try:
        # Run collect_data.py to update scores
        result = subprocess.run(
            ['python', 'collect_data.py'],
            capture_output=True,
            text=True,
            timeout=120
        )

        if result.returncode == 0:
            logger.success("Game scores updated successfully")
            return True
        else:
            logger.warning(f"Data collection completed with warnings: {result.stderr[:200]}")
            return True  # Continue anyway as partial updates may have succeeded
    except subprocess.TimeoutExpired:
        logger.error("Data collection timed out")
        return False
    except Exception as e:
        logger.error(f"Error updating scores: {e}")
        return False


def main(export=True, season=2025, update_scores=True):
    """Main performance tracking pipeline."""
    logger.info("=" * 60)
    logger.info("NFL PREDICTION PERFORMANCE TRACKER")
    logger.info("=" * 60)

    # Update scores first if requested
    if update_scores:
        update_game_scores(season)
        logger.info("")  # Blank line for spacing

    db = SessionLocal()

    try:
        # Get predictions with results
        df = get_predictions_with_results(db, season=season)

        if len(df) == 0:
            logger.warning("No predictions with finished games found")
            return

        # Calculate metrics
        metrics = calculate_overall_metrics(df)
        weekly = calculate_weekly_performance(df)
        calibration = calculate_confidence_calibration(df)
        favorites = analyze_by_favorites(df)

        # Display report
        display_report(metrics, weekly, calibration, favorites, df)

        # Save to database
        save_performance_to_db(db, metrics)

        # Export to CSV
        if export:
            export_results(df, weekly)

        logger.info("\n" + "=" * 60)
        logger.info("PERFORMANCE TRACKING COMPLETE")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error in performance tracking: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    import sys

    # Parse arguments
    export = '--no-export' not in sys.argv
    update_scores = '--no-update' not in sys.argv
    season = 2025  # Default to 2025

    # Check for season argument
    for arg in sys.argv[1:]:
        if arg.isdigit() and len(arg) == 4:
            season = int(arg)
            break

    main(export=export, season=season, update_scores=update_scores)
