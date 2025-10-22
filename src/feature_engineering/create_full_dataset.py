"""
Create comprehensive NFL dataset with all features for machine learning.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger


def load_database_data():
    """Load all data from database."""
    logger.info("Loading data from database...")
    db = SessionLocal()

    # Load games
    games_query = db.query(Game).all()
    games_data = []
    for game in games_query:
        games_data.append({
            'game_id': game.game_id,
            'season': game.season,
            'week': game.week,
            'game_type': game.game_type,
            'game_date': game.game_date,
            'home_team_id': game.home_team_id,
            'away_team_id': game.away_team_id,
            'home_score': game.home_score,
            'away_score': game.away_score,
            'home_spread': game.home_spread,
            'away_spread': game.away_spread,
            'total_line': game.total_line,
            'is_finished': game.is_finished,
            'stadium': game.stadium
        })
    games_df = pd.DataFrame(games_data)

    # Load teams
    teams_query = db.query(Team).all()
    teams_data = []
    for team in teams_query:
        teams_data.append({
            'team_id': team.id,
            'team_abbr': team.team_abbr,
            'team_name': team.team_name,
            'conference': team.conference,
            'division': team.division
        })
    teams_df = pd.DataFrame(teams_data)

    # Load team stats
    stats_query = db.query(TeamStats).all()
    stats_data = []
    for stat in stats_query:
        stats_data.append({
            'team_id': stat.team_id,
            'season': stat.season,
            'week': stat.week,
            'points_scored': stat.points_scored,
            'points_allowed': stat.points_allowed,
            'total_yards': stat.total_yards,
            'passing_yards': stat.passing_yards,
            'rushing_yards': stat.rushing_yards,
            'sacks': stat.sacks,
            'interceptions': stat.interceptions,
            'wins': stat.wins,
            'losses': stat.losses,
            'ties': stat.ties
        })
    stats_df = pd.DataFrame(stats_data)

    # Load advanced stats
    adv_query = db.query(AdvancedTeamStats).all()
    adv_data = []
    for adv in adv_query:
        adv_data.append({
            'team_id': adv.team_id,
            'season': adv.season,
            'week': adv.week,
            'rolling_avg_points_scored': adv.rolling_avg_points_scored,
            'rolling_avg_points_allowed': adv.rolling_avg_points_allowed,
            'rolling_5game_points_scored': adv.rolling_5game_points_scored,
            'rolling_5game_points_allowed': adv.rolling_5game_points_allowed,
            'season_avg_points_scored': adv.season_avg_points_scored,
            'season_avg_points_allowed': adv.season_avg_points_allowed,
            'yards_per_play': adv.yards_per_play,
            'points_trend': adv.points_trend,
            'performance_trend': adv.performance_trend
        })
    adv_df = pd.DataFrame(adv_data)

    db.close()

    logger.success(f"Loaded: {len(games_df)} games, {len(teams_df)} teams, {len(stats_df)} stats records")
    return games_df, teams_df, stats_df, adv_df


def load_collected_features():
    """Load features collected from nfl_data_py."""
    logger.info("Loading collected features...")

    features = {}

    try:
        features['qb_stats'] = pd.read_csv('data/raw/qb_stats_2021_2024.csv')
        logger.info(f"QB stats: {len(features['qb_stats'])} records")
    except:
        features['qb_stats'] = pd.DataFrame()

    try:
        features['qbr'] = pd.read_csv('data/raw/qbr_2021_2024.csv')
        logger.info(f"QBR: {len(features['qbr'])} records")
    except:
        features['qbr'] = pd.DataFrame()

    try:
        features['injuries'] = pd.read_csv('data/raw/injuries_2021_2024.csv')
        logger.info(f"Injuries: {len(features['injuries'])} records")
    except:
        features['injuries'] = pd.DataFrame()

    try:
        features['depth_charts'] = pd.read_csv('data/raw/depth_charts_2021_2024.csv')
        logger.info(f"Depth charts: {len(features['depth_charts'])} records")
    except:
        features['depth_charts'] = pd.DataFrame()

    try:
        features['environmental'] = pd.read_csv('data/raw/environmental_2021_2024.csv')
        logger.info(f"Environmental: {len(features['environmental'])} records")
    except:
        features['environmental'] = pd.DataFrame()

    try:
        features['ngs'] = pd.read_csv('data/raw/ngs_2021_2024.csv')
        logger.info(f"NGS: {len(features['ngs'])} records")
    except:
        features['ngs'] = pd.DataFrame()

    return features


def calculate_situational_features(games_df, teams_df):
    """Calculate rest days, travel distance, divisional games, etc."""
    logger.info("Calculating situational features...")

    games_df = games_df.copy()
    games_df['game_date'] = pd.to_datetime(games_df['game_date'])

    # Merge team info
    games_df = games_df.merge(
        teams_df[['team_id', 'team_abbr', 'division', 'conference']],
        left_on='home_team_id', right_on='team_id', how='left'
    ).rename(columns={'team_abbr': 'home_team', 'division': 'home_division', 'conference': 'home_conference'})

    games_df = games_df.merge(
        teams_df[['team_id', 'team_abbr', 'division', 'conference']],
        left_on='away_team_id', right_on='team_id', how='left'
    ).rename(columns={'team_abbr': 'away_team', 'division': 'away_division', 'conference': 'away_conference'})

    # Divisional game flag
    games_df['divisional_game_flag'] = (games_df['home_division'] == games_df['away_division']).astype(int)

    # Conference game flag
    games_df['conference_game_flag'] = (games_df['home_conference'] == games_df['away_conference']).astype(int)

    # Prime time flag (games after 6 PM ET - approximate based on typical scheduling)
    games_df['day_of_week'] = games_df['game_date'].dt.dayofweek
    games_df['prime_time_flag'] = ((games_df['day_of_week'] == 3) |  # Thursday
                                    (games_df['day_of_week'] == 6) |  # Sunday night
                                    (games_df['day_of_week'] == 0)).astype(int)  # Monday

    # Calculate rest days (approximate - need previous game date)
    games_df = games_df.sort_values(['home_team', 'game_date'])
    games_df['home_rest_days'] = games_df.groupby('home_team')['game_date'].diff().dt.days

    games_df = games_df.sort_values(['away_team', 'game_date'])
    games_df['away_rest_days'] = games_df.groupby('away_team')['game_date'].diff().dt.days

    # Short week flag (<7 days)
    games_df['home_short_week'] = (games_df['home_rest_days'] < 7).astype(int)
    games_df['away_short_week'] = (games_df['away_rest_days'] < 7).astype(int)

    logger.success("Situational features calculated")
    return games_df


def calculate_streaks_and_form(games_df, stats_df):
    """Calculate win/loss streaks and form indicators."""
    logger.info("Calculating streaks and form...")

    # Sort by team and date
    form_data = []

    for team_id in games_df['home_team_id'].unique():
        team_games = games_df[
            (games_df['home_team_id'] == team_id) | (games_df['away_team_id'] == team_id)
        ].sort_values('game_date')

        streak = 0
        streak_type = None

        for idx, game in team_games.iterrows():
            if not game['is_finished'] or pd.isna(game['home_score']):
                continue

            # Determine if team won
            if game['home_team_id'] == team_id:
                won = game['home_score'] > game['away_score']
                margin = game['home_score'] - game['away_score']
            else:
                won = game['away_score'] > game['home_score']
                margin = game['away_score'] - game['home_score']

            # Update streak
            if won:
                if streak_type == 'W':
                    streak += 1
                else:
                    streak = 1
                    streak_type = 'W'
            else:
                if streak_type == 'L':
                    streak += 1
                else:
                    streak = 1
                    streak_type = 'L'

            form_data.append({
                'game_id': game['game_id'],
                'team_id': team_id,
                'win_streak': streak if streak_type == 'W' else 0,
                'loss_streak': streak if streak_type == 'L' else 0,
                'last_game_margin': margin
            })

    form_df = pd.DataFrame(form_data)
    logger.success("Streaks and form calculated")
    return form_df


def calculate_elo_ratings(games_df):
    """Calculate ELO ratings for teams."""
    logger.info("Calculating ELO ratings...")

    K_FACTOR = 20
    HOME_ADVANTAGE = 100
    INITIAL_ELO = 1500

    # Initialize ELO ratings
    elo_ratings = {}
    elo_history = []

    for _, game in games_df.sort_values('game_date').iterrows():
        if not game['is_finished'] or pd.isna(game['home_score']):
            continue

        home_team = game['home_team_id']
        away_team = game['away_team_id']

        # Get current ELO or initialize
        home_elo = elo_ratings.get(home_team, INITIAL_ELO)
        away_elo = elo_ratings.get(away_team, INITIAL_ELO)

        # Expected scores
        home_expected = 1 / (1 + 10 ** ((away_elo - home_elo - HOME_ADVANTAGE) / 400))
        away_expected = 1 - home_expected

        # Actual result
        if game['home_score'] > game['away_score']:
            home_actual = 1
            away_actual = 0
        elif game['home_score'] < game['away_score']:
            home_actual = 0
            away_actual = 1
        else:
            home_actual = 0.5
            away_actual = 0.5

        # Update ELO
        new_home_elo = home_elo + K_FACTOR * (home_actual - home_expected)
        new_away_elo = away_elo + K_FACTOR * (away_actual - away_expected)

        # Store history before game
        elo_history.append({
            'game_id': game['game_id'],
            'home_team_id': home_team,
            'away_team_id': away_team,
            'home_elo_before': home_elo,
            'away_elo_before': away_elo,
            'elo_diff': home_elo - away_elo
        })

        # Update ratings
        elo_ratings[home_team] = new_home_elo
        elo_ratings[away_team] = new_away_elo

    elo_df = pd.DataFrame(elo_history)
    logger.success("ELO ratings calculated")
    return elo_df


def merge_all_features(games_df, stats_df, adv_df, features, form_df, elo_df, situational_df):
    """Merge all features into a single dataset."""
    logger.info("Merging all features...")

    # Start with games
    full_df = situational_df.copy()

    # Prepare stats dataframes with renamed columns
    home_stats = stats_df.copy()
    home_stats.columns = [f'home_{col}' if col not in ['team_id', 'season', 'week'] else col for col in home_stats.columns]

    away_stats = stats_df.copy()
    away_stats.columns = [f'away_{col}' if col not in ['team_id', 'season', 'week'] else col for col in away_stats.columns]

    # Merge home team stats
    home_stats_drop = home_stats.drop(columns=['team_id'])
    full_df = full_df.merge(
        home_stats_drop,
        left_on=['home_team_id', 'season', 'week'],
        right_on=['season', 'week'],
        how='left'
    )

    # Merge away team stats
    away_stats_drop = away_stats.drop(columns=['team_id'])
    full_df = full_df.merge(
        away_stats_drop,
        left_on=['away_team_id', 'season', 'week'],
        right_on=['season', 'week'],
        how='left',
        suffixes=('', '_dup')
    )
    # Drop duplicate season/week columns
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_dup')]]

    # Prepare advanced stats
    home_adv = adv_df.copy()
    home_adv.columns = [f'home_adv_{col}' if col not in ['team_id', 'season', 'week'] else col for col in home_adv.columns]
    home_adv_drop = home_adv.drop(columns=['team_id'])

    away_adv = adv_df.copy()
    away_adv.columns = [f'away_adv_{col}' if col not in ['team_id', 'season', 'week'] else col for col in away_adv.columns]
    away_adv_drop = away_adv.drop(columns=['team_id'])

    # Merge home team advanced stats
    full_df = full_df.merge(
        home_adv_drop,
        left_on=['home_team_id', 'season', 'week'],
        right_on=['season', 'week'],
        how='left',
        suffixes=('', '_dup')
    )
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_dup')]]

    # Merge away team advanced stats
    full_df = full_df.merge(
        away_adv_drop,
        left_on=['away_team_id', 'season', 'week'],
        right_on=['season', 'week'],
        how='left',
        suffixes=('', '_dup')
    )
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_dup')]]

    # Merge ELO ratings
    full_df = full_df.merge(elo_df, on='game_id', how='left', suffixes=('', '_elo_dup'))
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_elo_dup')]]

    # Merge form data for home team
    home_form = form_df[['game_id', 'team_id', 'win_streak', 'loss_streak', 'last_game_margin']].copy()
    home_form.columns = ['game_id', 'team_id', 'home_win_streak', 'home_loss_streak', 'home_last_margin']
    full_df = full_df.merge(
        home_form,
        left_on=['game_id', 'home_team_id'],
        right_on=['game_id', 'team_id'],
        how='left'
    ).drop(columns=['team_id'], errors='ignore')

    # Merge form data for away team
    away_form = form_df[['game_id', 'team_id', 'win_streak', 'loss_streak', 'last_game_margin']].copy()
    away_form.columns = ['game_id', 'team_id', 'away_win_streak', 'away_loss_streak', 'away_last_margin']
    full_df = full_df.merge(
        away_form,
        left_on=['game_id', 'away_team_id'],
        right_on=['game_id', 'team_id'],
        how='left'
    ).drop(columns=['team_id'], errors='ignore')

    # Merge environmental data
    if len(features['environmental']) > 0:
        full_df = full_df.merge(
            features['environmental'],
            on='game_id',
            how='left'
        )

    logger.success(f"Merged dataset: {len(full_df)} games, {len(full_df.columns)} features")
    return full_df


def main():
    """Main function to create full dataset."""
    logger.info("=" * 60)
    logger.info("Creating Full NFL Dataset")
    logger.info("=" * 60)

    # Load all data
    games_df, teams_df, stats_df, adv_df = load_database_data()
    features = load_collected_features()

    # Calculate situational features
    situational_df = calculate_situational_features(games_df, teams_df)

    # Calculate streaks and form
    form_df = calculate_streaks_and_form(games_df, stats_df)

    # Calculate ELO ratings
    elo_df = calculate_elo_ratings(games_df)

    # Merge everything
    full_df = merge_all_features(games_df, stats_df, adv_df, features, form_df, elo_df, situational_df)

    # Save
    output_file = 'nfl_historical_full_features.csv'
    full_df.to_csv(output_file, index=False)
    logger.success(f"Saved full dataset: {output_file}")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("DATASET SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total games: {len(full_df)}")
    logger.info(f"Total features: {len(full_df.columns)}")
    logger.info(f"Date range: {full_df['game_date'].min()} to {full_df['game_date'].max()}")
    logger.info(f"Seasons: {sorted(full_df['season'].unique())}")

    return full_df


if __name__ == "__main__":
    df = main()
