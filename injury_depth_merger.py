"""
NFL Injury Depth Chart Merger
==============================
Automatically merges weekly NFL injury data with team depth charts to identify
starters vs. backups and assign injury impact weights.

This script:
1. Loads scraped injury data and depth chart data
2. Normalizes and fuzzy-matches player names
3. Identifies starter status based on depth chart position
4. Calculates injury impact weights per team
5. Outputs merged data for model integration

Author: NFL Prediction Model Team
Date: 2025-10-16
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional
import glob
import logging
from rapidfuzz import fuzz
import nfl_data_py as nfl

# Configuration
DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw" / "injuries"
PROCESSED_DIR = DATA_DIR / "processed"
LOG_DIR = Path(__file__).parent / "logs"
DEPTH_CHART_FILE = DATA_DIR / "depth_charts_2021_2025.csv"
CURRENT_SEASON = 2025

# Impact weights
STARTER_WEIGHT = 1.0
BACKUP_WEIGHT = 0.4
DEPTH_WEIGHT = 0.2

# Fuzzy matching threshold
FUZZY_MATCH_THRESHOLD = 90

# Setup logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = LOG_DIR / "injury_depth_merger.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def clean_player_name(name: str) -> str:
    """
    Normalize player names for matching.

    Removes:
    - Suffixes (Jr., Sr., III, IV, etc.)
    - Extra whitespace
    - Special characters

    Args:
        name: Player name to clean

    Returns:
        Cleaned and normalized name
    """
    if pd.isna(name):
        return ""

    name = str(name).lower().strip()

    # Remove common suffixes
    suffixes = [' jr.', ' sr.', ' jr', ' sr', ' iii', ' ii', ' iv', ' v']
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[:-len(suffix)].strip()

    # Remove periods and extra spaces
    name = name.replace('.', '').replace('  ', ' ')

    return name


def load_injury_data() -> Tuple[pd.DataFrame, int]:
    """
    Load the most recent injury data from the raw directory.

    Returns:
        Tuple of (DataFrame, week_number)
    """
    logger.info("Loading injury data...")

    # Find the latest cleaned injury file
    injury_files = sorted(PROCESSED_DIR.glob("injuries_*_cleaned.csv"))

    if not injury_files:
        # Fallback to raw files if cleaned not available
        injury_files = sorted(RAW_DIR.glob("injuries_*.csv"))

    if not injury_files:
        raise FileNotFoundError(f"No injury files found in {RAW_DIR} or {PROCESSED_DIR}")

    latest_file = injury_files[-1]
    logger.info(f"Found latest injury file: {latest_file.name}")

    # Extract week number from filename (e.g., injuries_2025_week_6.csv)
    import re
    week_match = re.search(r'week[_\s]?(\d+)', latest_file.name)
    week = int(week_match.group(1)) if week_match else 1

    df = pd.read_csv(latest_file)

    # Standardize column names
    column_mapping = {
        'player_name': 'player_name',
        'team_name': 'team',
        'position': 'position',
        'game_status': 'status',
        'injury_type': 'body_part'
    }

    for old_col, new_col in column_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)

    # Clean player names
    df['player_name_clean'] = df['player_name'].apply(clean_player_name)

    logger.info(f"Loaded {len(df)} injury records for Week {week}")

    return df, week


def load_depth_chart_data(season: int = CURRENT_SEASON) -> pd.DataFrame:
    """
    Load depth chart data from local file or fetch from API.

    Args:
        season: NFL season year

    Returns:
        DataFrame with depth chart data
    """
    logger.info("Loading depth chart data...")

    # Try to load from local file first
    if DEPTH_CHART_FILE.exists():
        logger.info(f"Loading depth chart from: {DEPTH_CHART_FILE}")
        df = pd.read_csv(DEPTH_CHART_FILE)

        # Filter to recent seasons (last 2 years)
        if 'season' in df.columns:
            df = df[df['season'] >= season - 1]
            logger.info(f"Using depth chart data from seasons {season-1}-{season}")
    else:
        logger.warning(f"Local depth chart file not found: {DEPTH_CHART_FILE}")
        logger.info("Fetching live depth chart data from nfl_data_py...")

        try:
            # Fetch current season depth charts
            df = nfl.import_depth_charts([season])

            # Save for future use
            DEPTH_CHART_FILE.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DEPTH_CHART_FILE, index=False)
            logger.info(f"Saved depth chart data to: {DEPTH_CHART_FILE}")

        except Exception as e:
            logger.error(f"Could not fetch depth chart data: {e}")
            logger.warning("Attempting to use weekly roster data as fallback...")

            try:
                # Fallback to weekly rosters with depth info
                roster_df = nfl.import_weekly_rosters([season])
                latest_week = roster_df['week'].max()
                df = roster_df[roster_df['week'] == latest_week].copy()

                # Create depth chart position from roster data
                if 'depth_chart_position' not in df.columns:
                    df['depth_chart_position'] = 1  # Assume starter if no depth info

            except Exception as e2:
                logger.error(f"Fallback also failed: {e2}")
                raise FileNotFoundError(
                    "Could not load depth chart data from file or API. "
                    "Please provide depth_charts_2021_2025.csv"
                )

    # Standardize columns
    if 'full_name' in df.columns and 'player_name' not in df.columns:
        df['player_name'] = df['full_name']

    # Handle different position column names
    if 'pos_abb' in df.columns and 'position' not in df.columns:
        df['position'] = df['pos_abb']

    # Handle different depth column names
    if 'pos_rank' in df.columns and 'depth_chart_position' not in df.columns:
        df['depth_chart_position'] = df['pos_rank']

    # Clean player names
    df['player_name_clean'] = df['player_name'].apply(clean_player_name)

    # Parse depth chart position if it's a string like "QB1", "WR2"
    if 'depth_chart_position' in df.columns:
        df['depth_chart_position'] = df['depth_chart_position'].apply(
            lambda x: extract_depth_number(x) if pd.notna(x) else 3
        )
    else:
        df['depth_chart_position'] = 3  # Default to depth if missing

    logger.info(f"Loaded {len(df)} depth chart records")
    logger.info(f"Teams in depth chart: {df['team'].nunique()}")

    return df


def extract_depth_number(depth_str) -> int:
    """
    Extract depth number from depth chart position string.

    Examples:
        "QB1" → 1
        "WR2" → 2
        "1" → 1
        "Starter" → 1

    Args:
        depth_str: Depth chart position string

    Returns:
        Depth number (1-based)
    """
    if pd.isna(depth_str):
        return 3

    depth_str = str(depth_str).upper().strip()

    # Check for keywords
    if 'STARTER' in depth_str or depth_str == '1':
        return 1
    if 'BACKUP' in depth_str or depth_str == '2':
        return 2

    # Extract number from end of string (e.g., "QB1" → 1)
    import re
    match = re.search(r'(\d+)$', depth_str)
    if match:
        return int(match.group(1))

    return 3  # Default to depth


def fuzzy_match_players(
    injury_df: pd.DataFrame,
    depth_df: pd.DataFrame,
    threshold: int = FUZZY_MATCH_THRESHOLD
) -> pd.DataFrame:
    """
    Merge injury and depth chart data using exact and fuzzy matching.

    Args:
        injury_df: Injury data DataFrame
        depth_df: Depth chart DataFrame
        threshold: Minimum fuzzy match score (0-100)

    Returns:
        Merged DataFrame
    """
    logger.info("Merging injury and depth chart data...")

    # First, deduplicate depth chart to keep best (lowest) depth position per player
    depth_df_dedup = depth_df.sort_values('depth_chart_position').groupby(
        ['player_name_clean', 'team'], as_index=False
    ).first()

    logger.info(f"Deduplicated depth chart: {len(depth_df)} -> {len(depth_df_dedup)} unique players")

    # Try exact match on cleaned names and team
    merged = injury_df.merge(
        depth_df_dedup[['player_name_clean', 'team', 'depth_chart_position', 'position']],
        on=['player_name_clean', 'team'],
        how='left',
        suffixes=('', '_depth')
    )

    exact_matches = merged['depth_chart_position'].notna().sum()
    logger.info(f"Exact matches: {exact_matches}/{len(injury_df)}")

    # For unmatched players, try fuzzy matching
    unmatched = merged[merged['depth_chart_position'].isna()].copy()

    if len(unmatched) > 0:
        logger.info(f"Attempting fuzzy matching for {len(unmatched)} unmatched players...")

        fuzzy_matches = []

        for _, injury_row in unmatched.iterrows():
            team = injury_row['team']
            player_clean = injury_row['player_name_clean']

            # Get all players from same team in deduplicated depth chart
            team_depth = depth_df_dedup[depth_df_dedup['team'] == team]

            if len(team_depth) == 0:
                continue

            # Find best fuzzy match
            best_score = 0
            best_match = None

            for _, depth_row in team_depth.iterrows():
                score = fuzz.ratio(player_clean, depth_row['player_name_clean'])

                if score > best_score and score >= threshold:
                    best_score = score
                    best_match = depth_row

            if best_match is not None:
                fuzzy_matches.append({
                    'index': injury_row.name,
                    'depth_chart_position': best_match['depth_chart_position'],
                    'position_depth': best_match.get('position'),
                    'match_score': best_score,
                    'matched_name': best_match['player_name']
                })

                logger.info(
                    f"Fuzzy match ({best_score}%): {injury_row['player_name']} → "
                    f"{best_match['player_name']} ({team})"
                )

        # Apply fuzzy matches
        for match in fuzzy_matches:
            idx = match['index']
            merged.at[idx, 'depth_chart_position'] = match['depth_chart_position']
            if pd.isna(merged.at[idx, 'position']) and match.get('position_depth'):
                merged.at[idx, 'position'] = match['position_depth']

        logger.info(f"Fuzzy matches: {len(fuzzy_matches)}/{len(unmatched)}")

    # Fill missing depth positions with default (depth = 3)
    merged['depth_chart_position'] = merged['depth_chart_position'].fillna(3)

    return merged


def assign_starter_status(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign starter status and injury impact weight based on depth chart position.

    Args:
        df: DataFrame with depth_chart_position column

    Returns:
        DataFrame with starter_status and injury_impact_weight columns
    """
    logger.info("Assigning starter status and impact weights...")

    def get_status(depth: float) -> str:
        if depth == 1:
            return 'Starter'
        elif depth == 2:
            return 'Backup'
        else:
            return 'Depth'

    def get_base_weight(depth: float) -> float:
        if depth == 1:
            return STARTER_WEIGHT
        elif depth == 2:
            return BACKUP_WEIGHT
        else:
            return DEPTH_WEIGHT

    df['starter_status'] = df['depth_chart_position'].apply(get_status)
    df['base_injury_weight'] = df['depth_chart_position'].apply(get_base_weight)

    # Apply game status multiplier to account for injury severity
    df['injury_impact_weight'] = df.apply(
        lambda row: calculate_adjusted_injury_weight(
            row.get('base_injury_weight', 0),
            row.get('status', row.get('game_status', '')),
            row.get('practice_status', '')
        ),
        axis=1
    )

    # Log distribution
    status_counts = df['starter_status'].value_counts()
    logger.info(f"Starter status distribution:")
    for status, count in status_counts.items():
        logger.info(f"  {status}: {count} ({count/len(df)*100:.1f}%)")

    # Log severity distribution
    logger.info(f"\nInjury severity distribution:")
    logger.info(f"  Out: {(df['status'].str.upper() == 'OUT').sum() if 'status' in df.columns else 0}")
    logger.info(f"  Doubtful: {(df['status'].str.upper() == 'DOUBTFUL').sum() if 'status' in df.columns else 0}")
    logger.info(f"  Questionable: {(df['status'].str.upper() == 'QUESTIONABLE').sum() if 'status' in df.columns else 0}")
    logger.info(f"  Full Practice (healthy): {(df['practice_status'].str.contains('Full', case=False, na=False)).sum() if 'practice_status' in df.columns else 0}")

    return df


def calculate_adjusted_injury_weight(base_weight: float, game_status: str, practice_status: str) -> float:
    """
    Calculate adjusted injury weight based on game status and practice participation.

    Logic:
    - Out: Full impact (100% of base weight)
    - Doubtful: 75% impact (unlikely to play or heavily limited)
    - Questionable + DNP (Did Not Practice): 60% impact
    - Questionable + Limited: 35% impact
    - Questionable + Full: 10% impact (likely to play with minimal limitation)
    - No status + DNP: 60% impact (injured but status not finalized)
    - No status + Limited: 35% impact (managing injury)
    - No status + Full Practice: 0% impact (healthy)

    Args:
        base_weight: Base weight from depth chart (1.0 for starter, 0.4 for backup, 0.2 for depth)
        game_status: Game status (Out, Doubtful, Questionable, etc.)
        practice_status: Practice participation status

    Returns:
        Adjusted injury weight
    """
    game_status_upper = str(game_status).upper().strip() if not pd.isna(game_status) and game_status != '' else ''
    practice_status_lower = str(practice_status).lower() if not pd.isna(practice_status) else ''

    # If no game status, use practice status to infer injury impact
    if game_status_upper == '':
        # Check practice status
        if 'full' in practice_status_lower:
            # Full practice, no game status = healthy
            return 0.0
        elif 'limited' in practice_status_lower:
            # Limited practice, no game status = managing injury but likely to play
            return base_weight * 0.35
        elif 'did not' in practice_status_lower or 'dnp' in practice_status_lower:
            # Did not practice, no game status = injured but status not yet set
            return base_weight * 0.60
        else:
            # No practice info and no game status = assume healthy
            return 0.0

    # Out = definitely missing the game
    if 'OUT' in game_status_upper:
        return base_weight * 1.0

    # Doubtful = very unlikely to play (75% chance out)
    if 'DOUBTFUL' in game_status_upper:
        return base_weight * 0.75

    # Questionable = 50/50, but adjust based on practice participation
    if 'QUESTIONABLE' in game_status_upper:
        # Check practice status for better estimate
        if 'full' in practice_status_lower:
            # Full practice while questionable = likely to play with minimal impact
            return base_weight * 0.10
        elif 'limited' in practice_status_lower:
            # Limited practice = moderate impact
            return base_weight * 0.35
        elif 'did not' in practice_status_lower or 'dnp' in practice_status_lower:
            # Did not practice = higher chance to miss or be limited
            return base_weight * 0.60
        else:
            # Unknown practice status with questionable = assume moderate
            return base_weight * 0.40

    # If status exists but doesn't match above (Probable, etc.) = minimal impact
    return base_weight * 0.05


def compute_team_impact(df: pd.DataFrame, week: int) -> pd.DataFrame:
    """
    Aggregate injury impact by team.

    Args:
        df: Merged injury data with impact weights
        week: Week number

    Returns:
        DataFrame with team-level injury impact
    """
    logger.info("Computing team-level injury impact...")

    # Calculate total impact per team
    team_impact = df.groupby('team').agg({
        'injury_impact_weight': 'sum',
        'player_name': 'count',
        'starter_status': lambda x: (x == 'Starter').sum()
    }).reset_index()

    team_impact.columns = ['team', 'total_injury_impact', 'total_injuries', 'starters_injured']
    team_impact['week'] = week

    # Sort by impact
    team_impact = team_impact.sort_values('total_injury_impact', ascending=False)

    # Log top teams
    logger.info(f"\nTop 5 teams by injury impact (Week {week}):")
    for _, row in team_impact.head(5).iterrows():
        logger.info(
            f"  {row['team']}: {row['total_injury_impact']:.1f} impact "
            f"({row['starters_injured']} starters, {row['total_injuries']} total)"
        )

    return team_impact


def save_outputs(
    merged_df: pd.DataFrame,
    team_impact_df: pd.DataFrame,
    week: int
) -> Tuple[Path, Path]:
    """
    Save merged data and team impact to CSV files.

    Args:
        merged_df: Merged injury and depth chart data
        team_impact_df: Team-level injury impact
        week: Week number

    Returns:
        Tuple of (merged_file_path, team_impact_file_path)
    """
    logger.info("Saving output files...")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save merged data
    merged_file = PROCESSED_DIR / "injuries_with_roles.csv"

    output_columns = [
        'player_name', 'team', 'position', 'status', 'practice_status', 'body_part',
        'depth_chart_position', 'starter_status', 'base_injury_weight',
        'injury_impact_weight', 'week'
    ]

    # Only save columns that exist
    save_columns = [col for col in output_columns if col in merged_df.columns]
    merged_df[save_columns].to_csv(merged_file, index=False)

    logger.info(f"Saved merged data: {merged_file}")

    # Save team impact
    impact_file = PROCESSED_DIR / f"team_injury_impact_week{week}.csv"
    team_impact_df.to_csv(impact_file, index=False)

    logger.info(f"Saved team impact: {impact_file}")

    return merged_file, impact_file


def generate_summary_report(
    merged_df: pd.DataFrame,
    team_impact_df: pd.DataFrame,
    week: int
):
    """
    Generate and log a summary report.

    Args:
        merged_df: Merged injury and depth chart data
        team_impact_df: Team-level injury impact
        week: Week number
    """
    logger.info("\n" + "="*70)
    logger.info(f"INJURY DEPTH MERGER SUMMARY - WEEK {week}")
    logger.info("="*70)

    logger.info(f"\nTotal Players Analyzed: {len(merged_df)}")
    logger.info(f"Teams Affected: {merged_df['team'].nunique()}")

    # Breakdown by starter status
    logger.info(f"\nInjury Breakdown by Role:")
    for status in ['Starter', 'Backup', 'Depth']:
        count = (merged_df['starter_status'] == status).sum()
        total_weight = merged_df[merged_df['starter_status'] == status]['injury_impact_weight'].sum()
        logger.info(f"  {status}: {count} players ({total_weight:.1f} total impact)")

    # Unmatched players
    unmatched = merged_df[merged_df['depth_chart_position'] == 3]
    if len(unmatched) > 0:
        logger.info(f"\nUnmatched Players (defaulted to 'Depth'): {len(unmatched)}")
        for _, row in unmatched.head(10).iterrows():
            logger.info(f"  - {row['player_name']} ({row['team']}, {row.get('position', 'N/A')})")
        if len(unmatched) > 10:
            logger.info(f"  ... and {len(unmatched) - 10} more")

    # League-wide impact
    avg_impact = team_impact_df['total_injury_impact'].mean()
    max_impact = team_impact_df['total_injury_impact'].max()
    min_impact = team_impact_df['total_injury_impact'].min()

    logger.info(f"\nLeague-Wide Impact:")
    logger.info(f"  Average: {avg_impact:.1f}")
    logger.info(f"  Max: {max_impact:.1f} ({team_impact_df.iloc[0]['team']})")
    logger.info(f"  Min: {min_impact:.1f} ({team_impact_df.iloc[-1]['team']})")

    logger.info("="*70)


def main():
    """Main execution pipeline."""
    try:
        logger.info("="*70)
        logger.info("NFL INJURY DEPTH CHART MERGER")
        logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("="*70)

        # Step 1: Load injury data
        injury_df, week = load_injury_data()
        injury_df['week'] = week

        # Step 2: Load depth chart data
        depth_df = load_depth_chart_data(CURRENT_SEASON)

        # Step 3: Merge with fuzzy matching
        merged_df = fuzzy_match_players(injury_df, depth_df)

        # Step 4: Assign starter status and weights
        merged_df = assign_starter_status(merged_df)

        # Step 5: Compute team-level impact
        team_impact_df = compute_team_impact(merged_df, week)

        # Step 6: Save outputs
        merged_file, impact_file = save_outputs(merged_df, team_impact_df, week)

        # Step 7: Generate summary report
        generate_summary_report(merged_df, team_impact_df, week)

        logger.info(f"\nCompleted successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Outputs saved to: {PROCESSED_DIR}")

        return merged_file, impact_file

    except Exception as e:
        logger.error(f"Error in main pipeline: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
