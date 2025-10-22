"""
Create enhanced NFL dataset with all new features for improved machine learning.
Includes: home/away splits, defensive stats, QB stats, turnover differential, etc.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats, TeamInjuryReport, Stadium
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger


def load_enhanced_data():
    """Load all data from database including new features."""
    logger.info("Loading enhanced data from database...")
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
            'total_line': game.total_line,
            'is_finished': game.is_finished,
            'stadium': game.stadium,
            'weather': game.weather,
        })
    games_df = pd.DataFrame(games_data)

    # Load teams
    teams_query = db.query(Team).all()
    teams_data = []
    for team in teams_query:
        teams_data.append({
            'team_id': team.id,
            'team_abbr': team.team_abbr,
            'conference': team.conference,
            'division': team.division
        })
    teams_df = pd.DataFrame(teams_data)

    # Load team stats with ALL new columns
    stats_query = db.query(TeamStats).all()
    stats_data = []
    for stat in stats_query:
        stats_data.append({
            'team_id': stat.team_id,
            'season': stat.season,
            'week': stat.week,
            # Basic stats
            'points_scored': stat.points_scored,
            'points_allowed': stat.points_allowed,
            'total_yards': stat.total_yards,
            'passing_yards': stat.passing_yards,
            'rushing_yards': stat.rushing_yards,
            'yards_allowed': stat.yards_allowed,
            'passing_yards_allowed': stat.passing_yards_allowed,
            'rushing_yards_allowed': stat.rushing_yards_allowed,
            'sacks': stat.sacks,
            'interceptions': stat.interceptions,
            'turnovers': stat.turnovers,
            'turnovers_forced': stat.turnovers_forced,
            'turnover_differential': stat.turnover_differential,
            'wins': stat.wins,
            'losses': stat.losses,
            # Home/Away splits
            'home_wins': stat.home_wins,
            'home_losses': stat.home_losses,
            'away_wins': stat.away_wins,
            'away_losses': stat.away_losses,
            'points_scored_home': stat.points_scored_home,
            'points_scored_away': stat.points_scored_away,
            'points_allowed_home': stat.points_allowed_home,
            'points_allowed_away': stat.points_allowed_away,
            # Efficiency stats
            'third_down_conversions': stat.third_down_conversions,
            'third_down_attempts': stat.third_down_attempts,
            'third_down_pct': stat.third_down_pct,
            'third_down_defense_conversions': stat.third_down_defense_conversions,
            'third_down_defense_attempts': stat.third_down_defense_attempts,
            'third_down_defense_pct': stat.third_down_defense_pct,
            'red_zone_attempts': stat.red_zone_attempts,
            'red_zone_scores': stat.red_zone_scores,
            'red_zone_pct': stat.red_zone_pct,
            'time_of_possession_seconds': stat.time_of_possession_seconds,
            # QB stats
            'qb_rating': stat.qb_rating,
            'qb_completion_pct': stat.qb_completion_pct,
            'qb_touchdowns': stat.qb_touchdowns,
            'qb_interceptions': stat.qb_interceptions,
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
            'yards_per_play': adv.yards_per_play,
            'yards_per_pass_attempt': adv.yards_per_pass_attempt,
            'yards_per_rush_attempt': adv.yards_per_rush_attempt,
            'points_trend': adv.points_trend,
        })
    adv_df = pd.DataFrame(adv_data)

    # Load injury reports
    injury_query = db.query(TeamInjuryReport).all()
    injury_data = []
    for injury in injury_query:
        injury_data.append({
            'team_id': injury.team_id,
            'season': injury.season,
            'week': injury.week,
            'total_injuries': injury.total_injuries,
            'key_injuries_out': injury.key_injuries_out,
            'key_injuries_questionable': injury.key_injuries_questionable,
            'qb_out': injury.qb_out,
            'total_impact_score': injury.total_impact_score,
            'offensive_impact': injury.offensive_impact,
            'defensive_impact': injury.defensive_impact,
        })
    injury_df = pd.DataFrame(injury_data)

    # Load stadium data
    stadium_query = db.query(Stadium).all()
    stadium_data = []
    for stadium in stadium_query:
        stadium_data.append({
            'stadium_name': stadium.stadium_name,
            'stadium_type': stadium.stadium_type,
            'surface_type': stadium.surface_type,
            'elevation_feet': stadium.elevation_feet,
            'scoring_factor': stadium.scoring_factor,
            'home_field_advantage_points': stadium.home_field_advantage_points,
            'passing_factor': stadium.passing_factor,
            'rushing_factor': stadium.rushing_factor,
            'weather_impact_cold': stadium.weather_impact_cold,
            'weather_impact_wind': stadium.weather_impact_wind,
        })
    stadium_df = pd.DataFrame(stadium_data)

    db.close()

    logger.success(f"Loaded: {len(games_df)} games, {len(teams_df)} teams, {len(stats_df)} stats records, {len(injury_df)} injury reports, {len(stadium_df)} stadiums")
    return games_df, teams_df, stats_df, adv_df, injury_df, stadium_df


def calculate_days_rest(games_df):
    """Calculate days of rest before each game."""
    logger.info("Calculating days of rest...")

    games_df = games_df.copy()
    games_df['game_date'] = pd.to_datetime(games_df['game_date'])
    games_df = games_df.sort_values('game_date')

    # Calculate for home teams
    games_df['home_days_rest'] = games_df.groupby('home_team_id')['game_date'].diff().dt.days.fillna(7)

    # Calculate for away teams
    games_df['away_days_rest'] = games_df.groupby('away_team_id')['game_date'].diff().dt.days.fillna(7)

    logger.success("Days of rest calculated")
    return games_df


def calculate_situational_features(games_df, teams_df):
    """Calculate divisional/conference games and other situational features."""
    logger.info("Calculating situational features...")

    # Merge team info
    games_df = games_df.merge(
        teams_df[['team_id', 'team_abbr', 'division', 'conference']],
        left_on='home_team_id', right_on='team_id', how='left'
    ).rename(columns={'division': 'home_division', 'conference': 'home_conference', 'team_abbr': 'home_team'})

    games_df = games_df.merge(
        teams_df[['team_id', 'division', 'conference', 'team_abbr']],
        left_on='away_team_id', right_on='team_id', how='left', suffixes=('', '_away')
    ).rename(columns={'division': 'away_division', 'conference': 'away_conference', 'team_abbr': 'away_team'})

    # Divisional and conference flags
    games_df['divisional_game'] = (games_df['home_division'] == games_df['away_division']).astype(int)
    games_df['conference_game'] = (games_df['home_conference'] == games_df['away_conference']).astype(int)

    # Prime time (approximate)
    games_df['day_of_week'] = pd.to_datetime(games_df['game_date']).dt.dayofweek
    games_df['prime_time'] = ((games_df['day_of_week'] == 3) |  # Thursday
                               (games_df['day_of_week'] == 0)).astype(int)  # Monday

    logger.success("Situational features calculated")
    return games_df


def calculate_elo_ratings(games_df):
    """Calculate ELO ratings for teams."""
    logger.info("Calculating ELO ratings...")

    K_FACTOR = 20
    HOME_ADVANTAGE = 100
    INITIAL_ELO = 1500

    elo_ratings = {}
    elo_history = []

    for _, game in games_df.sort_values('game_date').iterrows():
        if not game['is_finished'] or pd.isna(game['home_score']):
            # Store current ELO even for future games
            home_elo = elo_ratings.get(game['home_team_id'], INITIAL_ELO)
            away_elo = elo_ratings.get(game['away_team_id'], INITIAL_ELO)

            elo_history.append({
                'game_id': game['game_id'],
                'home_elo': home_elo,
                'away_elo': away_elo,
                'elo_diff': home_elo - away_elo
            })
            continue

        home_team = game['home_team_id']
        away_team = game['away_team_id']

        home_elo = elo_ratings.get(home_team, INITIAL_ELO)
        away_elo = elo_ratings.get(away_team, INITIAL_ELO)

        # Expected scores
        home_expected = 1 / (1 + 10 ** ((away_elo - home_elo - HOME_ADVANTAGE) / 400))

        # Actual result
        if game['home_score'] > game['away_score']:
            home_actual = 1
        elif game['home_score'] < game['away_score']:
            home_actual = 0
        else:
            home_actual = 0.5

        # Store history BEFORE game
        elo_history.append({
            'game_id': game['game_id'],
            'home_elo': home_elo,
            'away_elo': away_elo,
            'elo_diff': home_elo - away_elo
        })

        # Update ELO AFTER game
        new_home_elo = home_elo + K_FACTOR * (home_actual - home_expected)
        new_away_elo = away_elo + K_FACTOR * ((1 - home_actual) - (1 - home_expected))

        elo_ratings[home_team] = new_home_elo
        elo_ratings[away_team] = new_away_elo

    elo_df = pd.DataFrame(elo_history)
    logger.success("ELO ratings calculated")
    return elo_df


def calculate_recent_performance(games_df, lookback=3):
    """Calculate win percentage and margin over last N games."""
    logger.info(f"Calculating recent performance (last {lookback} games)...")

    games_df = games_df.sort_values('game_date').copy()
    performance_data = []

    for _, game in games_df.iterrows():
        # Home team recent performance
        home_recent = games_df[
            ((games_df['home_team_id'] == game['home_team_id']) |
             (games_df['away_team_id'] == game['home_team_id'])) &
            (games_df['game_date'] < game['game_date']) &
            (games_df['is_finished'] == True)
        ].tail(lookback)

        home_wins = 0
        home_margins = []
        for _, g in home_recent.iterrows():
            if g['home_team_id'] == game['home_team_id']:
                if g['home_score'] > g['away_score']:
                    home_wins += 1
                home_margins.append(g['home_score'] - g['away_score'])
            else:
                if g['away_score'] > g['home_score']:
                    home_wins += 1
                home_margins.append(g['away_score'] - g['home_score'])

        # Away team recent performance
        away_recent = games_df[
            ((games_df['home_team_id'] == game['away_team_id']) |
             (games_df['away_team_id'] == game['away_team_id'])) &
            (games_df['game_date'] < game['game_date']) &
            (games_df['is_finished'] == True)
        ].tail(lookback)

        away_wins = 0
        away_margins = []
        for _, g in away_recent.iterrows():
            if g['home_team_id'] == game['away_team_id']:
                if g['home_score'] > g['away_score']:
                    away_wins += 1
                away_margins.append(g['home_score'] - g['away_score'])
            else:
                if g['away_score'] > g['home_score']:
                    away_wins += 1
                away_margins.append(g['away_score'] - g['home_score'])

        performance_data.append({
            'game_id': game['game_id'],
            f'home_last_{lookback}_wins': home_wins,
            f'home_last_{lookback}_win_pct': home_wins / max(len(home_recent), 1),
            f'home_avg_margin': np.mean(home_margins) if home_margins else 0,
            f'away_last_{lookback}_wins': away_wins,
            f'away_last_{lookback}_win_pct': away_wins / max(len(away_recent), 1),
            f'away_avg_margin': np.mean(away_margins) if away_margins else 0,
        })

    perf_df = pd.DataFrame(performance_data)
    logger.success("Recent performance calculated")
    return perf_df


def merge_all_features(games_df, stats_df, adv_df, injury_df, stadium_df, elo_df, perf_df):
    """Merge all features into a single dataset."""
    logger.info("Merging all features...")

    # Start with games
    full_df = games_df.copy()

    # Merge stadium features
    full_df = full_df.merge(
        stadium_df,
        left_on='stadium',
        right_on='stadium_name',
        how='left'
    )

    # Drop the duplicate stadium_name column
    if 'stadium_name' in full_df.columns:
        full_df = full_df.drop(columns=['stadium_name'])

    # Prepare stats dataframes - IMPORTANT: get stats from PREVIOUS week for predictions
    # For a game in week N, use stats from week N-1
    home_stats = stats_df.copy()
    home_stats['lookup_week'] = home_stats['week'] + 1  # Shift forward so week N stats apply to week N+1 games
    home_stats = home_stats.add_prefix('home_')
    home_stats = home_stats.rename(columns={'home_team_id': 'home_team_id_lookup', 'home_lookup_week': 'lookup_week', 'home_season': 'lookup_season'})

    away_stats = stats_df.copy()
    away_stats['lookup_week'] = away_stats['week'] + 1
    away_stats = away_stats.add_prefix('away_')
    away_stats = away_stats.rename(columns={'away_team_id': 'away_team_id_lookup', 'away_lookup_week': 'lookup_week', 'away_season': 'lookup_season'})

    # Merge home stats
    full_df = full_df.merge(
        home_stats,
        left_on=['home_team_id', 'season', 'week'],
        right_on=['home_team_id_lookup', 'lookup_season', 'lookup_week'],
        how='left',
        suffixes=('', '_h_drop')
    )

    # Merge away stats
    full_df = full_df.merge(
        away_stats,
        left_on=['away_team_id', 'season', 'week'],
        right_on=['away_team_id_lookup', 'lookup_season', 'lookup_week'],
        how='left',
        suffixes=('', '_a_drop')
    )

    # Drop duplicate columns
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_drop')]]

    # Merge advanced stats (also shifted by 1 week)
    home_adv = adv_df.copy()
    home_adv['lookup_week'] = home_adv['week'] + 1
    home_adv = home_adv.add_prefix('home_adv_')
    home_adv = home_adv.rename(columns={'home_adv_team_id': 'home_team_id_lookup', 'home_adv_lookup_week': 'lookup_week', 'home_adv_season': 'lookup_season'})

    away_adv = adv_df.copy()
    away_adv['lookup_week'] = away_adv['week'] + 1
    away_adv = away_adv.add_prefix('away_adv_')
    away_adv = away_adv.rename(columns={'away_adv_team_id': 'away_team_id_lookup', 'away_adv_lookup_week': 'lookup_week', 'away_adv_season': 'lookup_season'})

    full_df = full_df.merge(
        home_adv,
        left_on=['home_team_id', 'season', 'week'],
        right_on=['home_team_id_lookup', 'lookup_season', 'lookup_week'],
        how='left',
        suffixes=('', '_drop')
    )

    full_df = full_df.merge(
        away_adv,
        left_on=['away_team_id', 'season', 'week'],
        right_on=['away_team_id_lookup', 'lookup_season', 'lookup_week'],
        how='left',
        suffixes=('', '_drop')
    )

    full_df = full_df[[c for c in full_df.columns if not c.endswith('_drop') and not c.endswith('_lookup') and c != 'lookup_week' and c != 'lookup_season']]

    # Merge injury reports (use same week as the game - injury reports are for the game week)
    home_injury = injury_df.copy()
    home_injury = home_injury.add_prefix('home_injury_')
    home_injury = home_injury.rename(columns={
        'home_injury_team_id': 'home_team_id_lookup',
        'home_injury_season': 'season_lookup',
        'home_injury_week': 'week_lookup'
    })

    away_injury = injury_df.copy()
    away_injury = away_injury.add_prefix('away_injury_')
    away_injury = away_injury.rename(columns={
        'away_injury_team_id': 'away_team_id_lookup',
        'away_injury_season': 'season_lookup',
        'away_injury_week': 'week_lookup'
    })

    full_df = full_df.merge(
        home_injury,
        left_on=['home_team_id', 'season', 'week'],
        right_on=['home_team_id_lookup', 'season_lookup', 'week_lookup'],
        how='left',
        suffixes=('', '_drop')
    )

    full_df = full_df.merge(
        away_injury,
        left_on=['away_team_id', 'season', 'week'],
        right_on=['away_team_id_lookup', 'season_lookup', 'week_lookup'],
        how='left',
        suffixes=('', '_drop')
    )

    # Clean up injury merge columns
    full_df = full_df[[c for c in full_df.columns if not c.endswith('_drop') and not c.endswith('_lookup')]]

    # Rename injury columns to be cleaner
    full_df = full_df.rename(columns={
        'home_injury_total_injuries': 'home_total_injuries',
        'home_injury_key_injuries_out': 'home_key_injuries_out',
        'home_injury_key_injuries_questionable': 'home_key_injuries_questionable',
        'home_injury_qb_out': 'home_qb_out',
        'home_injury_total_impact_score': 'home_total_impact',
        'home_injury_offensive_impact': 'home_offensive_impact',
        'home_injury_defensive_impact': 'home_defensive_impact',
        'away_injury_total_injuries': 'away_total_injuries',
        'away_injury_key_injuries_out': 'away_key_injuries_out',
        'away_injury_key_injuries_questionable': 'away_key_injuries_questionable',
        'away_injury_qb_out': 'away_qb_out',
        'away_injury_total_impact_score': 'away_total_impact',
        'away_injury_offensive_impact': 'away_offensive_impact',
        'away_injury_defensive_impact': 'away_defensive_impact',
    })

    # Fill NaN injury values with 0 (no injuries if no report)
    injury_cols = [
        'home_total_injuries', 'home_key_injuries_out', 'home_key_injuries_questionable',
        'home_qb_out', 'home_total_impact', 'home_offensive_impact', 'home_defensive_impact',
        'away_total_injuries', 'away_key_injuries_out', 'away_key_injuries_questionable',
        'away_qb_out', 'away_total_impact', 'away_offensive_impact', 'away_defensive_impact'
    ]
    for col in injury_cols:
        if col in full_df.columns:
            full_df[col] = full_df[col].fillna(0)

    # Engineer stadium and weather features
    logger.info("Engineering stadium and weather features...")

    # Stadium type features (one-hot encoding)
    full_df['is_dome'] = (full_df['stadium_type'] == 'Dome').astype(int)
    full_df['is_outdoor'] = (full_df['stadium_type'] == 'Outdoor').astype(int)
    full_df['is_retractable'] = (full_df['stadium_type'] == 'Retractable').astype(int)

    # Altitude adjustment (normalized to 0-1 scale, Denver is ~5280 ft)
    full_df['altitude_factor'] = full_df['elevation_feet'].fillna(0) / 5280.0

    # Fill missing park factors with league average (1.0)
    full_df['scoring_factor'] = full_df['scoring_factor'].fillna(1.0)
    full_df['home_field_advantage_points'] = full_df['home_field_advantage_points'].fillna(0.0)
    full_df['passing_factor'] = full_df['passing_factor'].fillna(1.0)
    full_df['rushing_factor'] = full_df['rushing_factor'].fillna(1.0)

    # Extract weather features from JSON (if available)
    def extract_weather_features(weather_json):
        """Extract weather features from JSON."""
        if pd.isna(weather_json) or weather_json is None:
            return pd.Series({
                'temperature': None,
                'wind_speed': None,
                'precipitation': None,
                'is_bad_weather': 0
            })

        if isinstance(weather_json, dict):
            temp = weather_json.get('temperature')
            wind = weather_json.get('wind_speed', 0)
            precip = weather_json.get('precipitation', 0)

            # Bad weather: temp < 32F or wind > 15mph or precipitation > 0
            is_bad = 0
            if temp is not None and (temp < 32 or wind > 15 or precip > 0):
                is_bad = 1

            return pd.Series({
                'temperature': temp,
                'wind_speed': wind,
                'precipitation': precip,
                'is_bad_weather': is_bad
            })

        return pd.Series({
            'temperature': None,
            'wind_speed': None,
            'precipitation': None,
            'is_bad_weather': 0
        })

    weather_features = full_df['weather'].apply(extract_weather_features)
    full_df['temperature'] = weather_features['temperature']
    full_df['wind_speed'] = weather_features['wind_speed']
    full_df['precipitation'] = weather_features['precipitation']
    full_df['is_bad_weather'] = weather_features['is_bad_weather']

    # Fill missing weather with neutral values (temperate day)
    full_df['temperature'] = full_df['temperature'].fillna(70.0)
    full_df['wind_speed'] = full_df['wind_speed'].fillna(5.0)
    full_df['precipitation'] = full_df['precipitation'].fillna(0.0)

    # For dome games, override weather to neutral (not affected by weather)
    full_df.loc[full_df['is_dome'] == 1, 'temperature'] = 70.0
    full_df.loc[full_df['is_dome'] == 1, 'wind_speed'] = 0.0
    full_df.loc[full_df['is_dome'] == 1, 'precipitation'] = 0.0
    full_df.loc[full_df['is_dome'] == 1, 'is_bad_weather'] = 0

    logger.success("Stadium and weather features engineered")

    # Merge ELO ratings
    full_df = full_df.merge(elo_df, on='game_id', how='left')

    # Merge recent performance
    full_df = full_df.merge(perf_df, on='game_id', how='left')

    logger.success(f"Merged dataset: {len(full_df)} games, {len(full_df.columns)} features")
    return full_df


def main():
    """Main function to create enhanced dataset."""
    logger.info("=" * 60)
    logger.info("Creating Enhanced NFL Dataset")
    logger.info("=" * 60)

    # Load all data
    games_df, teams_df, stats_df, adv_df, injury_df, stadium_df = load_enhanced_data()

    # Calculate days of rest
    games_df = calculate_days_rest(games_df)

    # Calculate situational features
    games_df = calculate_situational_features(games_df, teams_df)

    # Calculate ELO ratings
    elo_df = calculate_elo_ratings(games_df)

    # Calculate recent performance
    perf_df = calculate_recent_performance(games_df, lookback=3)

    # Merge everything
    full_df = merge_all_features(games_df, stats_df, adv_df, injury_df, stadium_df, elo_df, perf_df)

    # Create target variable (home team win)
    full_df['home_win'] = (full_df['home_score'] > full_df['away_score']).astype(int)

    # Save
    output_file = 'nfl_enhanced_dataset.csv'
    full_df.to_csv(output_file, index=False)
    logger.success(f"Saved enhanced dataset: {output_file}")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("DATASET SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total games: {len(full_df)}")
    logger.info(f"Total features: {len(full_df.columns)}")
    logger.info(f"Features: {sorted([c for c in full_df.columns if c.startswith(('home_', 'away_'))])[:20]}")
    logger.info(f"Date range: {full_df['game_date'].min()} to {full_df['game_date'].max()}")
    logger.info(f"Seasons: {sorted(full_df['season'].unique())}")
    logger.info(f"Finished games: {full_df['is_finished'].sum()}")

    return full_df


if __name__ == "__main__":
    df = main()
