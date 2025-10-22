"""
Spread Performance Tracker
===========================
Tracks the accuracy of spread predictions from spread_predictor_live.py.

Features:
- Logs all predictions made
- Updates with actual game results
- Calculates win/loss record against the spread (ATS)
- Provides performance analytics and reports
- Tracks ROI assuming standard -110 odds

Usage:
    # Log predictions (run after generating predictions)
    python spread_performance_tracker.py --log

    # Update with results (run after games complete)
    python spread_performance_tracker.py --update

    # View performance report
    python spread_performance_tracker.py --report

    # View detailed analytics
    python spread_performance_tracker.py --analytics
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import glob
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team

# Directories
OUTPUT_DIR = Path("output")
TRACKER_DIR = Path("performance_tracking")
TRACKER_DIR.mkdir(exist_ok=True)

TRACKER_FILE = TRACKER_DIR / "spread_predictions_tracker.csv"
SUMMARY_FILE = TRACKER_DIR / "performance_summary.csv"


def get_latest_prediction_file():
    """Find the most recent spread prediction CSV file."""
    prediction_files = sorted(OUTPUT_DIR.glob("spread_predictions_week*.csv"))

    if not prediction_files:
        print("[ERROR] No prediction files found in output/")
        return None

    return prediction_files[-1]


def log_predictions():
    """
    Log new predictions from the latest CSV file to the tracker.
    """
    print("\n" + "="*70)
    print("LOGGING NEW PREDICTIONS")
    print("="*70)

    # Get latest prediction file
    pred_file = get_latest_prediction_file()
    if not pred_file:
        return

    print(f"\n[LOAD] Reading predictions from: {pred_file.name}")

    # Load predictions
    predictions_df = pd.read_csv(pred_file)

    # Extract week and season from filename
    # Format: spread_predictions_week7_2025_20251019_045958.csv
    filename_parts = pred_file.stem.split('_')
    week = int(filename_parts[2].replace('week', ''))
    season = int(filename_parts[3])
    timestamp = filename_parts[4] + '_' + filename_parts[5]

    print(f"[INFO] Season: {season}, Week: {week}")
    print(f"[INFO] Predictions: {len(predictions_df)}")

    # Add tracking columns
    predictions_df['season'] = season
    predictions_df['week'] = week
    predictions_df['prediction_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    predictions_df['game_finished'] = False
    predictions_df['actual_home_score'] = None
    predictions_df['actual_away_score'] = None
    predictions_df['actual_margin'] = None  # home_score - away_score
    predictions_df['recommended_covered'] = None  # True/False/Push
    predictions_df['result_updated'] = None

    # Create game_id for matching
    predictions_df['game_id'] = predictions_df.apply(
        lambda row: f"{season}_{week:02d}_{row['away_team']}_{row['home_team']}",
        axis=1
    )

    # Load existing tracker or create new one
    if TRACKER_FILE.exists():
        tracker_df = pd.read_csv(TRACKER_FILE)

        # Check for duplicates
        existing_ids = set(tracker_df['game_id'].values)
        new_predictions = predictions_df[~predictions_df['game_id'].isin(existing_ids)]

        if len(new_predictions) == 0:
            print(f"\n[INFO] All {len(predictions_df)} predictions already logged")
            return

        print(f"[INFO] Adding {len(new_predictions)} new predictions")
        print(f"[INFO] Skipping {len(predictions_df) - len(new_predictions)} duplicates")

        # Append new predictions
        tracker_df = pd.concat([tracker_df, new_predictions], ignore_index=True)
    else:
        print("[INFO] Creating new tracker file")
        tracker_df = predictions_df

    # Save tracker
    tracker_df.to_csv(TRACKER_FILE, index=False)
    print(f"\n[SUCCESS] Saved to: {TRACKER_FILE}")
    print(f"[TOTAL] {len(tracker_df)} predictions tracked")
    print("="*70 + "\n")


def update_results():
    """
    Update tracker with actual game results from the database.
    """
    print("\n" + "="*70)
    print("UPDATING GAME RESULTS")
    print("="*70)

    if not TRACKER_FILE.exists():
        print("\n[ERROR] No tracker file found. Run with --log first.")
        return

    # Load tracker
    tracker_df = pd.read_csv(TRACKER_FILE)
    print(f"\n[LOAD] Loaded {len(tracker_df)} tracked predictions")

    # Filter for games not yet updated
    pending_df = tracker_df[tracker_df['game_finished'] == False].copy()
    print(f"[INFO] {len(pending_df)} games pending result updates")

    if len(pending_df) == 0:
        print("[INFO] All games are already updated")
        return

    # Connect to database
    db = SessionLocal()
    updated_count = 0

    try:
        for idx, row in pending_df.iterrows():
            game_id = row['game_id']

            # Query database for this game
            game = db.query(Game).filter(Game.game_id == game_id).first()

            if not game:
                continue

            # Check if game is finished
            if game.is_finished and game.home_score is not None and game.away_score is not None:
                # Update tracker with actual results
                tracker_df.loc[tracker_df['game_id'] == game_id, 'game_finished'] = True
                tracker_df.loc[tracker_df['game_id'] == game_id, 'actual_home_score'] = game.home_score
                tracker_df.loc[tracker_df['game_id'] == game_id, 'actual_away_score'] = game.away_score

                # Calculate margin (home - away)
                actual_margin = game.home_score - game.away_score
                tracker_df.loc[tracker_df['game_id'] == game_id, 'actual_margin'] = actual_margin

                # Determine if recommendation covered
                recommended_team = row['recommendation'].split(' ')[0]

                # Get the spread for the recommended team
                if recommended_team == row['home_team']:
                    spread = row['home_spread']
                    # Home team covers if: (home_score + spread) > away_score
                    covered_by = actual_margin + spread
                else:
                    spread = row['away_spread']
                    # Away team covers if: (away_score + spread) > home_score
                    covered_by = -actual_margin + spread

                # Determine result
                if covered_by > 0:
                    result = 'WIN'
                elif covered_by < 0:
                    result = 'LOSS'
                else:
                    result = 'PUSH'

                tracker_df.loc[tracker_df['game_id'] == game_id, 'recommended_covered'] = result
                tracker_df.loc[tracker_df['game_id'] == game_id, 'result_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                updated_count += 1

                print(f"[UPDATE] {row['away_team']} @ {row['home_team']}: {game.away_score}-{game.home_score} -> {result}")

    finally:
        db.close()

    # Save updated tracker
    tracker_df.to_csv(TRACKER_FILE, index=False)

    print(f"\n[SUCCESS] Updated {updated_count} game results")
    print(f"[SAVE] Saved to: {TRACKER_FILE}")
    print("="*70 + "\n")


def generate_report():
    """
    Generate and display performance report.
    """
    print("\n" + "="*70)
    print("SPREAD PREDICTION PERFORMANCE REPORT")
    print("="*70)

    if not TRACKER_FILE.exists():
        print("\n[ERROR] No tracker file found. Run with --log first.")
        return

    # Load tracker
    tracker_df = pd.read_csv(TRACKER_FILE)

    # Filter for completed games only
    completed_df = tracker_df[tracker_df['game_finished'] == True].copy()

    if len(completed_df) == 0:
        print("\n[INFO] No completed games yet. Run with --update after games finish.")
        return

    print(f"\n[TOTAL] {len(completed_df)} completed predictions analyzed")
    print(f"[PENDING] {len(tracker_df) - len(completed_df)} games not yet finished\n")

    # Calculate overall stats
    wins = len(completed_df[completed_df['recommended_covered'] == 'WIN'])
    losses = len(completed_df[completed_df['recommended_covered'] == 'LOSS'])
    pushes = len(completed_df[completed_df['recommended_covered'] == 'PUSH'])

    total_decided = wins + losses
    win_pct = (wins / total_decided * 100) if total_decided > 0 else 0

    # Calculate ROI (assuming standard -110 odds, need 52.38% to break even)
    # Win = +0.909 units (risk 1.1 to win 1)
    # Loss = -1.1 units
    # Push = 0 units
    units_won = wins * 0.909
    units_lost = losses * 1.1
    net_units = units_won - units_lost
    roi = (net_units / total_decided * 100) if total_decided > 0 else 0

    print("OVERALL PERFORMANCE")
    print("-" * 70)
    print(f"Record (ATS):        {wins}-{losses}-{pushes}")
    print(f"Win Percentage:      {win_pct:.1f}%")
    print(f"Units Won:           {units_won:.2f}")
    print(f"Units Lost:          {units_lost:.2f}")
    print(f"Net Units:           {net_units:+.2f}")
    print(f"ROI:                 {roi:+.1f}%")

    # Confidence tier analysis
    print("\n" + "-" * 70)
    print("PERFORMANCE BY CONFIDENCE TIER")
    print("-" * 70)

    # Parse confidence percentage
    completed_df['confidence_pct'] = completed_df['confidence'].str.rstrip('%').astype(float)

    tiers = [
        ('Elite (75%+)', 75, 100),
        ('High (65-75%)', 65, 75),
        ('Medium (55-65%)', 55, 65),
        ('Low (<55%)', 0, 55)
    ]

    for tier_name, min_conf, max_conf in tiers:
        tier_df = completed_df[
            (completed_df['confidence_pct'] >= min_conf) &
            (completed_df['confidence_pct'] < max_conf)
        ]

        if len(tier_df) == 0:
            continue

        tier_wins = len(tier_df[tier_df['recommended_covered'] == 'WIN'])
        tier_losses = len(tier_df[tier_df['recommended_covered'] == 'LOSS'])
        tier_pushes = len(tier_df[tier_df['recommended_covered'] == 'PUSH'])
        tier_decided = tier_wins + tier_losses
        tier_win_pct = (tier_wins / tier_decided * 100) if tier_decided > 0 else 0

        print(f"\n{tier_name}:")
        print(f"  Record: {tier_wins}-{tier_losses}-{tier_pushes} ({tier_win_pct:.1f}%)")
        print(f"  Games:  {len(tier_df)}")

    # Weekly breakdown
    print("\n" + "-" * 70)
    print("PERFORMANCE BY WEEK")
    print("-" * 70)

    for week in sorted(completed_df['week'].unique()):
        week_df = completed_df[completed_df['week'] == week]
        week_wins = len(week_df[week_df['recommended_covered'] == 'WIN'])
        week_losses = len(week_df[week_df['recommended_covered'] == 'LOSS'])
        week_pushes = len(week_df[week_df['recommended_covered'] == 'PUSH'])
        week_decided = week_wins + week_losses
        week_win_pct = (week_wins / week_decided * 100) if week_decided > 0 else 0

        print(f"\nWeek {week}: {week_wins}-{week_losses}-{week_pushes} ({week_win_pct:.1f}%)")

    print("\n" + "="*70 + "\n")

    # Save summary
    summary_df = pd.DataFrame([{
        'generated_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_predictions': len(completed_df),
        'wins': wins,
        'losses': losses,
        'pushes': pushes,
        'win_percentage': win_pct,
        'net_units': net_units,
        'roi': roi
    }])

    summary_df.to_csv(SUMMARY_FILE, index=False)
    print(f"[SAVE] Summary saved to: {SUMMARY_FILE}\n")


def generate_analytics():
    """
    Generate detailed analytics and insights.
    """
    print("\n" + "="*70)
    print("DETAILED ANALYTICS")
    print("="*70)

    if not TRACKER_FILE.exists():
        print("\n[ERROR] No tracker file found. Run with --log first.")
        return

    tracker_df = pd.read_csv(TRACKER_FILE)
    completed_df = tracker_df[tracker_df['game_finished'] == True].copy()

    if len(completed_df) == 0:
        print("\n[INFO] No completed games yet.")
        return

    completed_df['confidence_pct'] = completed_df['confidence'].str.rstrip('%').astype(float)

    # Best picks
    print("\nBEST PICKS (Wins)")
    print("-" * 70)
    wins_df = completed_df[completed_df['recommended_covered'] == 'WIN'].sort_values('confidence_pct', ascending=False)

    for idx, row in wins_df.head(5).iterrows():
        print(f"{row['away_team']} @ {row['home_team']} - {row['recommendation']} - {row['confidence']} ✓")

    # Worst picks
    print("\nWORST PICKS (Losses)")
    print("-" * 70)
    losses_df = completed_df[completed_df['recommended_covered'] == 'LOSS'].sort_values('confidence_pct', ascending=False)

    for idx, row in losses_df.head(5).iterrows():
        print(f"{row['away_team']} @ {row['home_team']} - {row['recommendation']} - {row['confidence']} ✗")

    # Home vs Away betting
    print("\n" + "-" * 70)
    print("HOME vs AWAY RECOMMENDATIONS")
    print("-" * 70)

    for bet_type in ['home', 'away']:
        if bet_type == 'home':
            type_df = completed_df[completed_df['recommendation'].str.startswith(completed_df['home_team'])]
        else:
            type_df = completed_df[completed_df['recommendation'].str.startswith(completed_df['away_team'])]

        type_wins = len(type_df[type_df['recommended_covered'] == 'WIN'])
        type_losses = len(type_df[type_df['recommended_covered'] == 'LOSS'])
        type_decided = type_wins + type_losses
        type_win_pct = (type_wins / type_decided * 100) if type_decided > 0 else 0

        print(f"\nBetting {bet_type.upper()} teams: {type_wins}-{type_losses} ({type_win_pct:.1f}%)")

    print("\n" + "="*70 + "\n")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Spread Prediction Performance Tracker')
    parser.add_argument('--log', action='store_true', help='Log new predictions')
    parser.add_argument('--update', action='store_true', help='Update with game results')
    parser.add_argument('--report', action='store_true', help='Generate performance report')
    parser.add_argument('--analytics', action='store_true', help='Generate detailed analytics')

    args = parser.parse_args()

    if args.log:
        log_predictions()
    elif args.update:
        update_results()
    elif args.report:
        generate_report()
    elif args.analytics:
        generate_analytics()
    else:
        # Default: show help
        parser.print_help()


if __name__ == "__main__":
    main()
