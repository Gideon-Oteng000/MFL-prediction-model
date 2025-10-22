"""
NFL Injury Scoring System
=========================
Calculates team injury impact scores (0-100) based on injury severity,
position importance, and practice participation.

Score Interpretation:
- 0-20: Minimal impact (fully healthy or minor injuries)
- 21-40: Low impact (some injuries, mostly questionable)
- 41-60: Moderate impact (multiple injuries, some starters)
- 61-80: High impact (significant injuries, key players out)
- 81-100: Severe impact (decimated by injuries)

Author: NFL Prediction Model Team
Date: 2025-10-16
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Set
from datetime import datetime
import nfl_data_py as nfl

# Configuration
PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
CURRENT_SEASON = 2025

# Starter multiplier - starters have full impact, backups have reduced impact
STARTER_MULTIPLIER = 1.0      # Full impact for starters
BACKUP_MULTIPLIER = 0.3       # 30% impact for backups (still matters, but less)

# Use fallback method by default (more reliable for current/future seasons)
USE_SNAP_COUNT_METHOD = False  # Set to True to try snap counts (may not work for 2025)

# Position Importance Weights (0-10 scale)
POSITION_WEIGHTS = {
    # Offense - High Impact
    'QB': 10.0,   # Quarterback is most critical
    'RB': 7.5,    # Running back
    'WR': 7.0,    # Wide receiver
    'TE': 6.0,    # Tight end
    'LT': 6.5,    # Left tackle (protects QB blindside)
    'RT': 5.5,    # Right tackle
    'LG': 5.0,    # Left guard
    'RG': 5.0,    # Right guard
    'C': 5.5,     # Center (calls protections)
    'OL': 5.5,    # Generic offensive line
    'T': 6.0,     # Generic tackle
    'G': 5.0,     # Generic guard
    'FB': 4.0,    # Fullback

    # Defense - Medium Impact
    'EDGE': 7.0,  # Edge rusher
    'DE': 6.5,    # Defensive end
    'DT': 5.5,    # Defensive tackle
    'NT': 5.0,    # Nose tackle
    'DL': 5.5,    # Generic defensive line
    'LB': 6.0,    # Linebacker
    'ILB': 6.0,   # Inside linebacker
    'OLB': 6.5,   # Outside linebacker
    'MLB': 6.5,   # Middle linebacker
    'CB': 7.0,    # Cornerback
    'S': 6.0,     # Safety
    'SS': 6.0,    # Strong safety
    'FS': 6.0,    # Free safety
    'DB': 6.5,    # Generic defensive back

    # Special Teams - Low Impact
    'K': 3.0,     # Kicker
    'P': 2.5,     # Punter
    'LS': 1.5,    # Long snapper
    'KR': 2.0,    # Kick returner
    'PR': 2.5,    # Punt returner
}

# Game Status Weights (multiplier for injury severity)
GAME_STATUS_WEIGHTS = {
    'Out': 1.0,              # Fully out - maximum impact
    'Doubtful': 0.8,         # Unlikely to play
    'Questionable': 0.5,     # 50/50 chance
    'Probable': 0.2,         # Likely to play
    '': 0.3,                 # Unknown status - assume questionable
}

# Practice Status Weights (additional multiplier)
PRACTICE_STATUS_WEIGHTS = {
    'DNP': 1.0,              # Did not practice - worst case
    'Did Not Participate': 1.0,
    'Limited': 0.6,          # Limited practice
    'Limited Participation': 0.6,
    'Full': 0.2,             # Full practice - minimal impact
    'Full Participation': 0.2,
    '': 0.5,                 # Unknown - assume limited
}


def normalize_team_name(team: str) -> str:
    """Normalize team abbreviations to standard format"""
    if pd.isna(team) or not team:
        return 'UNK'

    team = str(team).upper().strip()

    # Handle common variations
    team_map = {
        'LA': 'LAR',      # Rams
        'LAC': 'LAC',     # Chargers
        'LV': 'LV',       # Raiders
        'NO': 'NO',       # Saints
        'NE': 'NE',       # Patriots
        'GB': 'GB',       # Packers
        'TB': 'TB',       # Buccaneers
        'KC': 'KC',       # Chiefs
        'SF': 'SF',       # 49ers
    }

    return team_map.get(team, team)


def get_position_weight(position: str) -> float:
    """Get importance weight for a position"""
    if pd.isna(position) or not position:
        return 3.0  # Default for unknown positions

    pos = str(position).upper().strip()
    return POSITION_WEIGHTS.get(pos, 3.0)


def get_game_status_weight(status: str) -> float:
    """Get weight based on game status"""
    if pd.isna(status):
        status = ''

    status = str(status).strip()

    # Check for exact matches first
    if status in GAME_STATUS_WEIGHTS:
        return GAME_STATUS_WEIGHTS[status]

    # Check for partial matches
    status_lower = status.lower()
    if 'out' in status_lower:
        return GAME_STATUS_WEIGHTS['Out']
    elif 'doubt' in status_lower:
        return GAME_STATUS_WEIGHTS['Doubtful']
    elif 'question' in status_lower:
        return GAME_STATUS_WEIGHTS['Questionable']
    elif 'probable' in status_lower:
        return GAME_STATUS_WEIGHTS['Probable']

    return GAME_STATUS_WEIGHTS['']


def get_practice_status_weight(status: str) -> float:
    """Get weight based on practice participation"""
    if pd.isna(status):
        status = ''

    status = str(status).strip()

    # Check for exact matches first
    if status in PRACTICE_STATUS_WEIGHTS:
        return PRACTICE_STATUS_WEIGHTS[status]

    # Check for partial matches
    status_lower = status.lower()
    if 'did not' in status_lower or 'dnp' in status_lower:
        return PRACTICE_STATUS_WEIGHTS['DNP']
    elif 'limited' in status_lower:
        return PRACTICE_STATUS_WEIGHTS['Limited']
    elif 'full' in status_lower:
        return PRACTICE_STATUS_WEIGHTS['Full']

    return PRACTICE_STATUS_WEIGHTS['']


def get_team_starters(season: int = CURRENT_SEASON) -> Dict[str, Set[str]]:
    """
    Get starters for each team using snap count data

    Players with the most snaps in their position group are considered starters.
    This is much more accurate than depth chart data.

    Returns:
        Dictionary mapping team abbreviations to sets of starter names
    """
    # Use fallback method by default for reliability
    if not USE_SNAP_COUNT_METHOD:
        return get_team_starters_fallback(season)

    try:
        print(f"[STARTERS] Fetching snap count data for {season}...")

        # Try to get snap counts from nfl_data_py
        try:
            # Get participation/snap data (most recent weeks)
            snap_df = nfl.import_snap_counts([season])

            # Get the most recent 3 weeks to identify current starters
            if 'week' in snap_df.columns:
                recent_weeks = snap_df['week'].nlargest(3).unique()
                snap_df = snap_df[snap_df['week'].isin(recent_weeks)]

            print(f"[STARTERS] Analyzing snap counts from recent weeks...")

        except Exception as e:
            print(f"[STARTERS] Snap count data not available: {e}")
            print(f"[STARTERS] Falling back to simple position-based starter identification...")
            return get_team_starters_fallback(season)

        starters_by_team = {}

        # For each team, identify starters by position based on snap counts
        for team in snap_df['team'].unique():
            if pd.isna(team):
                continue

            team_snaps = snap_df[snap_df['team'] == team]
            starters = set()

            # Group by player and sum their snaps
            player_snaps = team_snaps.groupby(['player', 'position']).agg({
                'offense_snaps': 'sum',
                'defense_snaps': 'sum',
                'st_snaps': 'sum'
            }).reset_index()

            # For each position, take top players by snap count
            positions_to_check = ['QB', 'RB', 'WR', 'TE', 'T', 'G', 'C', 'OL',
                                'DE', 'DT', 'LB', 'CB', 'S', 'DB', 'EDGE', 'DL']

            for pos in positions_to_check:
                pos_players = player_snaps[player_snaps['position'] == pos]

                if len(pos_players) == 0:
                    continue

                # Determine number of starters for this position
                num_starters = {
                    'QB': 1, 'RB': 2, 'WR': 3, 'TE': 2,  # Offense
                    'T': 2, 'G': 2, 'C': 1, 'OL': 5,      # O-Line
                    'DE': 2, 'DT': 2, 'EDGE': 2, 'DL': 4, # D-Line
                    'LB': 3, 'CB': 3, 'S': 2, 'DB': 5     # Defense
                }.get(pos, 2)

                # Calculate total snaps (offense + defense + special teams)
                pos_players['total_snaps'] = (
                    pos_players['offense_snaps'].fillna(0) +
                    pos_players['defense_snaps'].fillna(0) +
                    pos_players['st_snaps'].fillna(0)
                )

                # Get top players by snap count
                top_players = pos_players.nlargest(num_starters, 'total_snaps')

                for _, player_row in top_players.iterrows():
                    player_name = player_row['player']
                    # Only add if they have significant snaps (>100 total)
                    if player_row['total_snaps'] > 100:
                        player_name_clean = str(player_name).lower().strip()
                        starters.add(player_name_clean)

            starters_by_team[team] = starters

        total_starters = sum(len(s) for s in starters_by_team.values())
        print(f"[STARTERS] Identified {total_starters} starters across {len(starters_by_team)} teams")

        return starters_by_team

    except Exception as e:
        print(f"[WARN] Could not fetch starter data: {e}")
        print(f"[WARN] Falling back to simple position-based identification...")
        return get_team_starters_fallback(season)


def get_team_starters_fallback(season: int = CURRENT_SEASON) -> Dict[str, Set[str]]:
    """
    Fallback method: Use simple heuristic based on key positions

    Identifies key skill positions that are most likely starters:
    - All QBs, top RBs, top WRs, top TEs
    - This is a conservative estimate (marks more players as starters)

    Returns:
        Dictionary mapping team abbreviations to sets of starter names
    """
    try:
        # Get roster data
        try:
            roster_df = nfl.import_weekly_rosters([season])
            if 'week' in roster_df.columns:
                latest_week = roster_df['week'].max()
                roster_df = roster_df[roster_df['week'] == latest_week]
        except:
            try:
                roster_df = nfl.import_seasonal_rosters([season])
            except:
                roster_df = nfl.import_seasonal_rosters([season - 1])

        starters_by_team = {}

        # Key positions that are almost always starters if listed
        starter_positions = ['QB', 'RB', 'WR', 'TE', 'LT', 'RT', 'C',
                           'CB', 'S', 'LB', 'DE', 'DT', 'EDGE']

        for team in roster_df['team'].unique():
            if pd.isna(team):
                continue

            team_roster = roster_df[roster_df['team'] == team]
            starters = set()

            for _, player in team_roster.iterrows():
                player_name = player.get('player_name')
                position = player.get('position')

                if pd.isna(player_name):
                    continue

                # Mark as starter if in key positions
                if position in starter_positions:
                    player_name_clean = str(player_name).lower().strip()
                    starters.add(player_name_clean)

            starters_by_team[team] = starters

        total_starters = sum(len(s) for s in starters_by_team.values())
        print(f"[STARTERS] Identified {total_starters} potential starters (conservative estimate)")

        return starters_by_team

    except Exception as e:
        print(f"[WARN] Could not fetch roster data: {e}")
        print(f"[WARN] All players will be weighted equally (no starter/backup distinction)")
        return {}


def is_player_starter(player_name: str, team: str, starters_by_team: Dict[str, Set[str]]) -> bool:
    """
    Check if a player is a starter

    Args:
        player_name: Player's name
        team: Team abbreviation
        starters_by_team: Dictionary of starters per team

    Returns:
        True if player is a starter, False otherwise
    """
    if not starters_by_team:
        return True  # If no starter data, assume everyone is a starter (safe default)

    if team not in starters_by_team:
        return True  # If team not found, assume starter

    player_name_clean = str(player_name).lower().strip()
    return player_name_clean in starters_by_team[team]


def calculate_player_injury_score(row: pd.Series, starters_by_team: Dict[str, Set[str]] = None) -> float:
    """
    Calculate injury impact score for a single player

    Formula:
    Score = Position_Weight × Game_Status_Weight × Practice_Status_Weight × Starter_Multiplier

    Args:
        row: DataFrame row with player injury data
        starters_by_team: Dictionary of starters per team (optional)

    Returns:
        Injury impact score
    """
    pos_weight = get_position_weight(row['position'])
    game_weight = get_game_status_weight(row['game_status'])
    practice_weight = get_practice_status_weight(row['practice_status'])

    # Check if player is a starter
    if starters_by_team is not None:
        is_starter = is_player_starter(row['player_name'], row['team_name'], starters_by_team)
        starter_multiplier = STARTER_MULTIPLIER if is_starter else BACKUP_MULTIPLIER
    else:
        # No starter data available, treat all as starters
        starter_multiplier = STARTER_MULTIPLIER

    return pos_weight * game_weight * practice_weight * starter_multiplier


def calculate_team_injury_scores(injury_file: Path = None, season: int = CURRENT_SEASON, week: int = None, use_starter_detection: bool = True) -> Dict[str, float]:
    """
    Calculate injury impact scores for all teams

    Args:
        injury_file: Path to cleaned injury CSV (default: latest cleaned file)
        season: NFL season year
        week: NFL week number
        use_starter_detection: Whether to differentiate starters from backups (default: True)

    Returns:
        Dictionary mapping team abbreviations to injury scores (0-100)
    """
    # Find the latest cleaned injury file
    if injury_file is None:
        cleaned_files = sorted(PROCESSED_DIR.glob("injuries_*_cleaned.csv"))
        if not cleaned_files:
            raise FileNotFoundError(f"No cleaned injury files found in {PROCESSED_DIR}")
        injury_file = cleaned_files[-1]

    print(f"[LOAD] Loading injury data from: {injury_file.name}")
    df = pd.read_csv(injury_file)

    if df.empty:
        print("[WARN] No injury data found")
        return {}

    # Get starter data if enabled
    starters_by_team = None
    if use_starter_detection:
        starters_by_team = get_team_starters(season)

    # Calculate individual player injury scores with starter detection
    df['injury_score'] = df.apply(
        lambda row: calculate_player_injury_score(row, starters_by_team),
        axis=1
    )

    # Normalize team names
    df['team_normalized'] = df['team_name'].apply(normalize_team_name)

    # Show starter vs backup breakdown
    if starters_by_team:
        starters_injured = sum(
            1 for _, row in df.iterrows()
            if is_player_starter(row['player_name'], row['team_name'], starters_by_team)
            and get_game_status_weight(row['game_status']) >= 0.5
        )
        backups_injured = len(df) - starters_injured
        print(f"[INFO] {starters_injured} starters injured (100% weight), {backups_injured} backups injured (30% weight)")

    # Aggregate by team
    team_scores = df.groupby('team_normalized')['injury_score'].sum()

    # Normalize to 0-100 scale
    # Maximum theoretical score: 10 starters × 10.0 weight × 1.0 × 1.0 = 100
    # In practice, scores above 60 are very rare
    max_score = 100.0
    team_scores_normalized = (team_scores / max_score * 100).clip(0, 100)

    return team_scores_normalized.to_dict()


def get_team_injury_score(team: str, injury_scores: Dict[str, float] = None, injury_file: Path = None) -> float:
    """
    Get injury score for a specific team

    Args:
        team: Team abbreviation (e.g., 'KC', 'SF')
        injury_scores: Pre-calculated scores dict (optional)
        injury_file: Path to injury file (optional)

    Returns:
        Injury score (0-100), or 0.0 if team not found
    """
    if injury_scores is None:
        injury_scores = calculate_team_injury_scores(injury_file)

    team_normalized = normalize_team_name(team)
    return injury_scores.get(team_normalized, 0.0)


def print_injury_report(injury_scores: Dict[str, float], top_n: int = 10):
    """Print formatted injury report"""
    print("\n" + "="*70)
    print("NFL TEAM INJURY IMPACT SCORES")
    print("="*70)

    # Sort by score descending
    sorted_scores = sorted(injury_scores.items(), key=lambda x: x[1], reverse=True)

    print(f"\nTop {top_n} Most Injured Teams:")
    print("-" * 70)
    print(f"{'Rank':<6} {'Team':<8} {'Score':<10} {'Impact Level':<20}")
    print("-" * 70)

    for i, (team, score) in enumerate(sorted_scores[:top_n], 1):
        if score >= 80:
            level = "SEVERE"
        elif score >= 60:
            level = "HIGH"
        elif score >= 40:
            level = "MODERATE"
        elif score >= 20:
            level = "LOW"
        else:
            level = "MINIMAL"

        print(f"{i:<6} {team:<8} {score:>6.1f}    {level:<20}")

    print("\n" + "="*70)
    print(f"Total Teams: {len(injury_scores)}")
    print(f"Average Score: {np.mean(list(injury_scores.values())):.1f}")
    print(f"Median Score: {np.median(list(injury_scores.values())):.1f}")
    print("="*70)


def save_injury_scores(injury_scores: Dict[str, float], season: int = CURRENT_SEASON, week: int = None) -> str:
    """Save injury scores to CSV file"""
    # Determine week from latest injury file if not provided
    if week is None:
        cleaned_files = sorted(PROCESSED_DIR.glob("injuries_*_cleaned.csv"))
        if cleaned_files:
            # Extract week from filename: injuries_2025_week_6_cleaned.csv
            import re
            match = re.search(r'week_(\d+)', cleaned_files[-1].name)
            week = int(match.group(1)) if match else 1
        else:
            week = 1

    # Create DataFrame
    df = pd.DataFrame([
        {'team': team, 'injury_score': score, 'week': week, 'season': season}
        for team, score in injury_scores.items()
    ])

    # Sort by score descending
    df = df.sort_values('injury_score', ascending=False)

    # Save to CSV
    filename = f"injury_scores_{season}_week_{week}.csv"
    filepath = PROCESSED_DIR / filename
    df.to_csv(filepath, index=False)

    print(f"[SAVE] Injury scores saved to: {filepath}")
    return str(filepath)


def get_latest_injury_scores() -> Dict[str, float]:
    """Convenience function to get latest injury scores"""
    return calculate_team_injury_scores()


if __name__ == "__main__":
    # Calculate and display injury scores
    print("[NFL] Calculating team injury impact scores...\n")

    try:
        injury_scores = calculate_team_injury_scores()
        print_injury_report(injury_scores, top_n=15)

        # Save to CSV
        saved_file = save_injury_scores(injury_scores)
        print(f"\nScores available programmatically via:")
        print(f"  from injury_scoring import get_latest_injury_scores")
        print(f"  scores = get_latest_injury_scores()")

    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("[INFO] Run injury_scraper.py first to collect injury data")
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        raise
