"""
Performance Dashboard - View model performance, version history, and predictions.

Usage: python dashboard.py
"""
import sys
import os
sys.path.insert(0, '.')

from src.utils.model_versioning import ModelVersionManager
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Prediction
from datetime import datetime
from loguru import logger


def show_model_versions():
    """Display model version history."""
    manager = ModelVersionManager()
    manager.print_history()


def show_prediction_accuracy():
    """Calculate and display prediction accuracy."""
    db = SessionLocal()

    try:
        # Get all predictions with actual results
        predictions = db.query(Prediction).join(Game).filter(
            Game.is_finished == True
        ).all()

        if not predictions:
            logger.warning("No predictions with results found")
            return

        correct = 0
        total = 0

        for pred in predictions:
            game = pred.game
            if game.home_score is None or game.away_score is None:
                continue

            # Determine actual winner
            actual_home_win = game.home_score > game.away_score

            # Determine predicted winner (win_probability > 0.5 means home win)
            predicted_home_win = pred.win_probability > 0.5

            if actual_home_win == predicted_home_win:
                correct += 1

            total += 1

        if total > 0:
            accuracy = correct / total
            print("\n" + "="*80)
            print("PREDICTION ACCURACY (REAL GAMES)")
            print("="*80)
            print(f"Correct: {correct}/{total} ({accuracy*100:.2f}%)")
            print(f"Wrong:   {total-correct}/{total}")
            print("="*80 + "\n")
        else:
            logger.warning("No predictions with results to evaluate")

    finally:
        db.close()


def show_weekly_stats():
    """Show statistics by week."""
    db = SessionLocal()

    try:
        # Get predictions grouped by week
        predictions = db.query(Prediction).join(Game).all()

        weekly_stats = {}

        for pred in predictions:
            game = pred.game
            week_key = (game.season, game.week)

            if week_key not in weekly_stats:
                weekly_stats[week_key] = {
                    'total': 0,
                    'correct': 0,
                    'high_confidence_correct': 0,
                    'high_confidence_total': 0
                }

            stats = weekly_stats[week_key]
            stats['total'] += 1

            if game.is_finished and game.home_score is not None:
                actual_home_win = game.home_score > game.away_score
                predicted_home_win = pred.win_probability > 0.5

                if actual_home_win == predicted_home_win:
                    stats['correct'] += 1

                # Track high confidence predictions (>65%)
                if pred.confidence_score > 0.65:
                    stats['high_confidence_total'] += 1
                    if actual_home_win == predicted_home_win:
                        stats['high_confidence_correct'] += 1

        print("\n" + "="*80)
        print("WEEKLY PREDICTION PERFORMANCE")
        print("="*80)
        print(f"{'Week':<15} {'Total':<10} {'Correct':<10} {'Accuracy':<15} {'High Conf Acc'}")
        print("-"*80)

        for (season, week), stats in sorted(weekly_stats.items()):
            if stats['total'] == 0:
                continue

            accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            high_conf_acc = (stats['high_confidence_correct'] / stats['high_confidence_total']
                            if stats['high_confidence_total'] > 0 else 0)

            week_label = f"{season} W{week}"
            print(f"{week_label:<15} {stats['total']:<10} {stats['correct']:<10} "
                  f"{accuracy*100:>6.1f}%{'':>8} "
                  f"{high_conf_acc*100:>6.1f}% ({stats['high_confidence_correct']}/{stats['high_confidence_total']})")

        print("="*80 + "\n")

    finally:
        db.close()


def show_recent_predictions():
    """Show most recent predictions."""
    db = SessionLocal()

    try:
        predictions = db.query(Prediction).join(Game).order_by(
            Game.game_date.desc()
        ).limit(15).all()

        print("\n" + "="*80)
        print("RECENT PREDICTIONS")
        print("="*80)

        for pred in predictions:
            game = pred.game
            home_team = game.home_team.team_abbr
            away_team = game.away_team.team_abbr

            predicted_winner = home_team if pred.win_probability > 0.5 else away_team
            confidence = pred.confidence_score

            result = ""
            if game.is_finished and game.home_score is not None:
                actual_winner = home_team if game.home_score > game.away_score else away_team
                correct = "✓" if actual_winner == predicted_winner else "✗"
                result = f"{correct} {actual_winner} won"

            print(f"Week {game.week}: {away_team} @ {home_team} → "
                  f"Predicted: {predicted_winner} ({confidence*100:.1f}%) {result}")

        print("="*80 + "\n")

    finally:
        db.close()


def show_feature_importance():
    """Show feature importance from latest training."""
    import pandas as pd

    try:
        df = pd.read_csv('feature_importance_enhanced.csv')

        print("\n" + "="*80)
        print("TOP 20 MOST IMPORTANT FEATURES")
        print("="*80)

        for idx, row in df.head(20).iterrows():
            importance_bar = "█" * int(row['importance'] * 200)
            print(f"{idx+1:2d}. {row['feature']:<35} {row['importance']:.4f} {importance_bar}")

        print("="*80 + "\n")

    except FileNotFoundError:
        logger.warning("Feature importance file not found. Train the model first.")


def main_menu():
    """Interactive dashboard menu."""
    while True:
        print("\n" + "="*80)
        print("NFL PREDICTION MODEL DASHBOARD")
        print("="*80)
        print("\n1. Model Version History")
        print("2. Overall Prediction Accuracy")
        print("3. Weekly Performance Stats")
        print("4. Recent Predictions")
        print("5. Feature Importance")
        print("6. All Stats (Full Report)")
        print("0. Exit")

        choice = input("\nSelect option: ")

        if choice == '1':
            show_model_versions()
        elif choice == '2':
            show_prediction_accuracy()
        elif choice == '3':
            show_weekly_stats()
        elif choice == '4':
            show_recent_predictions()
        elif choice == '5':
            show_feature_importance()
        elif choice == '6':
            show_model_versions()
            show_prediction_accuracy()
            show_weekly_stats()
            show_feature_importance()
        elif choice == '0':
            print("\nExiting dashboard...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Command line mode
        command = sys.argv[1].lower()
        if command == 'versions':
            show_model_versions()
        elif command == 'accuracy':
            show_prediction_accuracy()
        elif command == 'weekly':
            show_weekly_stats()
        elif command == 'recent':
            show_recent_predictions()
        elif command == 'features':
            show_feature_importance()
        elif command == 'all':
            show_model_versions()
            show_prediction_accuracy()
            show_weekly_stats()
            show_feature_importance()
        else:
            print("Usage: python dashboard.py [versions|accuracy|weekly|recent|features|all]")
    else:
        # Interactive mode
        main_menu()
