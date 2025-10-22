"""
NFL Injury Team Name Corrector
===============================
Fixes team name mismatches in scraped injury reports by cross-checking
player names with official NFL rosters from nfl_data_py.

Run after injury_scraper.py to correct any mislabeled teams.

Author: NFL Prediction Model Team
Date: 2025-10-16
"""

import pandas as pd
import nfl_data_py as nfl
from pathlib import Path
from datetime import datetime
import sys

# Configuration
DATA_DIR = Path(__file__).parent / "data" / "raw" / "injuries"
PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
CURRENT_SEASON = 2025


def get_latest_injury_file() -> Path:
    """Find the most recent injury CSV file"""
    injury_files = sorted(DATA_DIR.glob("injuries_*.csv"))
    if not injury_files:
        raise FileNotFoundError(f"No injury files found in {DATA_DIR}")
    return injury_files[-1]


def correct_team_assignments(injury_file: Path = None, season: int = CURRENT_SEASON):
    """
    Correct team assignments in injury data using official NFL rosters

    Args:
        injury_file: Path to injury CSV (default: latest file)
        season: NFL season year (default: CURRENT_SEASON)
    """
    # Load injury data
    if injury_file is None:
        injury_file = get_latest_injury_file()

    print(f"[LOAD] Loading injury data from: {injury_file.name}")
    df_injuries = pd.read_csv(injury_file)

    original_teams = df_injuries['team_name'].copy()
    total_records = len(df_injuries)

    # Fetch official NFL rosters
    print(f"[FETCH] Fetching official NFL rosters for {season}...")
    try:
        roster_df = nfl.import_seasonal_rosters([season])
    except Exception as e:
        print(f"[WARN] Could not fetch {season} rosters: {e}")
        print(f"[FETCH] Trying {season-1} rosters as fallback...")
        try:
            roster_df = nfl.import_seasonal_rosters([season-1])
        except:
            print(f"[ERROR] Could not fetch rosters. Using weekly rosters instead...")
            roster_df = nfl.import_weekly_rosters([season])

    # Prepare roster data
    roster_df = roster_df[['player_name', 'team', 'position']].dropna()
    roster_df['player_name_clean'] = roster_df['player_name'].str.lower().str.strip()
    roster_df = roster_df.rename(columns={'team': 'team_official'})

    # Prepare injury data
    df_injuries['player_name_clean'] = df_injuries['player_name'].str.lower().str.strip()

    # Merge to find correct teams
    print("[MATCH] Matching players to official rosters...")
    merged = df_injuries.merge(
        roster_df[['player_name_clean', 'team_official']],
        on='player_name_clean',
        how='left'
    )

    # Count corrections
    corrections = 0
    corrections_detail = []

    for idx, row in merged.iterrows():
        if pd.notna(row['team_official']):
            # Normalize team names for comparison
            original_team = str(row['team_name']).lower().strip()
            official_team = str(row['team_official']).upper()

            # Check if correction is needed
            if official_team not in original_team.upper():
                corrections += 1
                corrections_detail.append({
                    'player': row['player_name'],
                    'wrong_team': row['team_name'],
                    'correct_team': official_team
                })
                # Apply correction
                merged.at[idx, 'team_name'] = official_team

    # Clean up
    merged.drop(columns=['player_name_clean', 'team_official'], inplace=True)

    # Ensure processed directory exists
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save cleaned file
    cleaned_filename = injury_file.stem + "_cleaned.csv"
    cleaned_file = PROCESSED_DIR / cleaned_filename

    print(f"[SAVE] Writing corrected data to: {cleaned_file}")
    merged.to_csv(cleaned_file, index=False)

    # Print summary
    print("\n" + "="*70)
    print("[SUCCESS] Team name correction complete")
    print(f"Total records: {total_records}")
    print(f"Teams corrected: {corrections}")
    print(f"Correction rate: {(corrections/total_records*100):.1f}%")

    if corrections > 0 and corrections <= 20:
        print(f"\nCorrected players:")
        for detail in corrections_detail[:10]:  # Show first 10
            print(f"  • {detail['player']} : {detail['wrong_team']} → {detail['correct_team']}")
        if len(corrections_detail) > 10:
            print(f"  ... and {len(corrections_detail)-10} more")

    print(f"\nCleaned file: {cleaned_file}")
    print("="*70)

    return str(cleaned_file)


def correct_latest():
    """Convenience function to correct the latest injury file"""
    return correct_team_assignments()


if __name__ == "__main__":
    # Allow command line usage
    if len(sys.argv) > 1:
        injury_file = Path(sys.argv[1])
        if not injury_file.exists():
            print(f"[ERROR] File not found: {injury_file}")
            sys.exit(1)
        correct_team_assignments(injury_file)
    else:
        correct_latest()
