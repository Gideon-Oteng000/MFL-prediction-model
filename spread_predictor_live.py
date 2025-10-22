"""
Live Spread Predictor - Weekly NFL Against the Spread (ATS) Predictions

This module generates real-time spread predictions for upcoming NFL games using
the pre-trained spread_predictor_model. It fetches the latest game data, prepares
features, and outputs predictions with confidence scores.

Usage:
    python spread_predictor_live.py                    # Predict upcoming week
    python spread_predictor_live.py --week 7           # Specific week
    python spread_predictor_live.py --season 2025      # Specific season
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_

from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats, Stadium, TeamInjuryReport
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# Import injury scoring module
try:
    from injury_scoring import get_latest_injury_scores, get_team_injury_score, normalize_team_name
    INJURY_SCORES_AVAILABLE = True
except ImportError:
    INJURY_SCORES_AVAILABLE = False


def load_spread_model(model_path='models/spread_predictor_model.pkl'):
    """
    Load the trained spread prediction model.

    Args:
        model_path: Path to the saved model file

    Returns:
        Dictionary containing model and feature list
    """
    logger.info(f"Loading spread prediction model from {model_path}...")

    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        logger.error("Please train the model first using: python spread_predictor.py")
        sys.exit(1)

    model_data = joblib.load(model_path)
    model = model_data['model']
    features = model_data['features']

    logger.success(f"Model loaded successfully ({len(features)} features)")
    return model, features


def get_upcoming_games(db: Session, specific_week=None, specific_season=None):
    """
    Get upcoming games from the database.

    Args:
        db: Database session
        specific_week: Optional specific week number
        specific_season: Optional specific season

    Returns:
        List of Game objects
    """
    logger.info("Fetching upcoming games...")

    today = datetime.now()

    if specific_week and specific_season:
        # Get games for specific week/season
        upcoming = db.query(Game).filter(
            Game.season == specific_season,
            Game.week == specific_week,
            Game.game_type == 'REG'
        ).order_by(Game.game_date).all()
        logger.info(f"Found {len(upcoming)} games for Season {specific_season}, Week {specific_week}")
    else:
        # Get the next upcoming week's games
        next_game = db.query(Game).filter(
            Game.is_finished == False,
            Game.game_date >= today - timedelta(days=1),
            Game.game_type == 'REG'
        ).order_by(Game.game_date).first()

        if not next_game:
            logger.warning("No upcoming games found")
            return []

        # Get all games from that week
        upcoming = db.query(Game).filter(
            Game.season == next_game.season,
            Game.week == next_game.week,
            Game.game_type == 'REG'
        ).order_by(Game.game_date).all()

        logger.info(f"Found {len(upcoming)} games for upcoming Week {next_game.week} (Season {next_game.season})")

    return upcoming


def calculate_elo_ratings(db: Session):
    """
    Calculate current ELO ratings for all teams.

    Returns:
        Dictionary mapping team_id to current ELO rating
    """
    logger.info("Calculating current ELO ratings...")

    K = 20
    HOME_ADV = 100
    elo_ratings = {}

    # Get all finished games ordered by date
    games = db.query(Game).filter(
        Game.is_finished == True
    ).order_by(Game.game_date).all()

    for game in games:
        if game.home_score is not None and game.away_score is not None:
            home_id = game.home_team_id
            away_id = game.away_team_id

            home_elo = elo_ratings.get(home_id, 1500)
            away_elo = elo_ratings.get(away_id, 1500)

            home_expected = 1 / (1 + 10 ** ((away_elo - home_elo - HOME_ADV) / 400))
            home_actual = 1 if game.home_score > game.away_score else (0.5 if game.home_score == game.away_score else 0)

            elo_ratings[home_id] = home_elo + K * (home_actual - home_expected)
            elo_ratings[away_id] = away_elo + K * ((1 - home_actual) - (1 - home_expected))

    logger.success(f"ELO ratings calculated for {len(elo_ratings)} teams")
    return elo_ratings


def get_team_stats(db: Session, team_id, season, week):
    """Get most recent team stats before the given week."""
    stats = db.query(TeamStats).filter(
        TeamStats.team_id == team_id,
        TeamStats.season == season,
        TeamStats.week < week
    ).order_by(TeamStats.week.desc()).first()

    return stats


def get_advanced_stats(db: Session, team_id, season, week):
    """Get most recent advanced stats before the given week."""
    adv_stats = db.query(AdvancedTeamStats).filter(
        AdvancedTeamStats.team_id == team_id,
        AdvancedTeamStats.season == season,
        AdvancedTeamStats.week < week
    ).order_by(AdvancedTeamStats.week.desc()).first()

    return adv_stats


def get_injury_report(db: Session, team_id, season, week):
    """Get injury report for the given week."""
    injury_report = db.query(TeamInjuryReport).filter(
        TeamInjuryReport.team_id == team_id,
        TeamInjuryReport.season == season,
        TeamInjuryReport.week == week
    ).first()

    return injury_report


def calculate_days_rest(db: Session, team_id, current_game_date):
    """Calculate days of rest for a team before a game."""
    last_game = db.query(Game).filter(
        ((Game.home_team_id == team_id) | (Game.away_team_id == team_id)),
        Game.game_date < current_game_date,
        Game.is_finished == True
    ).order_by(Game.game_date.desc()).first()

    if last_game:
        return (current_game_date - last_game.game_date).days
    return 7  # Default


def calculate_recent_performance(db: Session, team_id, current_game_date, lookback=3):
    """Calculate recent performance metrics (last N games)."""
    recent_games = db.query(Game).filter(
        ((Game.home_team_id == team_id) | (Game.away_team_id == team_id)),
        Game.game_date < current_game_date,
        Game.is_finished == True
    ).order_by(Game.game_date.desc()).limit(lookback).all()

    if not recent_games:
        return {'wins': 0, 'win_pct': 0, 'avg_margin': 0}

    wins = 0
    margins = []

    for game in recent_games:
        if game.home_team_id == team_id:
            if game.home_score > game.away_score:
                wins += 1
            margins.append(game.home_score - game.away_score)
        else:
            if game.away_score > game.home_score:
                wins += 1
            margins.append(game.away_score - game.home_score)

    return {
        'wins': wins,
        'win_pct': wins / len(recent_games),
        'avg_margin': sum(margins) / len(margins) if margins else 0
    }


def prepare_game_features(game, elo_ratings, db: Session, required_features):
    """
    Prepare all features for a single game, matching the training schema.

    Args:
        game: Game object
        elo_ratings: Dictionary of current ELO ratings
        db: Database session
        required_features: List of feature names from trained model

    Returns:
        Dictionary of feature values
    """
    features = {}

    # ELO ratings
    features['home_elo'] = elo_ratings.get(game.home_team_id, 1500)
    features['away_elo'] = elo_ratings.get(game.away_team_id, 1500)
    features['elo_diff'] = features['home_elo'] - features['away_elo']

    # Betting line
    features['home_spread'] = game.home_spread if game.home_spread is not None else 0.0

    # Get team stats
    home_stats = get_team_stats(db, game.home_team_id, game.season, game.week)
    away_stats = get_team_stats(db, game.away_team_id, game.season, game.week)

    # Get advanced stats
    home_adv = get_advanced_stats(db, game.home_team_id, game.season, game.week)
    away_adv = get_advanced_stats(db, game.away_team_id, game.season, game.week)

    # Get injury reports
    home_injury = get_injury_report(db, game.home_team_id, game.season, game.week)
    away_injury = get_injury_report(db, game.away_team_id, game.season, game.week)

    # Team record
    if home_stats:
        features['home_wins'] = home_stats.wins or 0
        features['home_losses'] = home_stats.losses or 0
        features['home_home_wins'] = home_stats.home_wins or 0
        features['home_home_losses'] = home_stats.home_losses or 0
        features['home_turnover_differential'] = home_stats.turnover_differential or 0
        features['home_yards_allowed'] = home_stats.yards_allowed or 350
        features['home_points_allowed'] = home_stats.points_allowed or 22
        features['home_third_down_pct'] = home_stats.third_down_pct or 0.40
        features['home_red_zone_pct'] = home_stats.red_zone_pct or 0.55
        features['home_qb_rating'] = home_stats.qb_rating or 85.0
    else:
        features.update({
            'home_wins': 0, 'home_losses': 0, 'home_home_wins': 0, 'home_home_losses': 0,
            'home_turnover_differential': 0, 'home_yards_allowed': 350,
            'home_points_allowed': 22, 'home_third_down_pct': 0.40,
            'home_red_zone_pct': 0.55, 'home_qb_rating': 85.0
        })

    if away_stats:
        features['away_wins'] = away_stats.wins or 0
        features['away_losses'] = away_stats.losses or 0
        features['away_away_wins'] = away_stats.away_wins or 0
        features['away_away_losses'] = away_stats.away_losses or 0
        features['away_turnover_differential'] = away_stats.turnover_differential or 0
        features['away_yards_allowed'] = away_stats.yards_allowed or 350
        features['away_points_allowed'] = away_stats.points_allowed or 22
        features['away_third_down_pct'] = away_stats.third_down_pct or 0.40
        features['away_red_zone_pct'] = away_stats.red_zone_pct or 0.55
        features['away_qb_rating'] = away_stats.qb_rating or 85.0
    else:
        features.update({
            'away_wins': 0, 'away_losses': 0, 'away_away_wins': 0, 'away_away_losses': 0,
            'away_turnover_differential': 0, 'away_yards_allowed': 350,
            'away_points_allowed': 22, 'away_third_down_pct': 0.40,
            'away_red_zone_pct': 0.55, 'away_qb_rating': 85.0
        })

    # Advanced stats
    if home_adv:
        features['home_adv_yards_per_play'] = home_adv.yards_per_play or 5.5
        features['home_adv_yards_per_pass_attempt'] = home_adv.yards_per_pass_attempt or 7.0
        features['home_adv_yards_per_rush_attempt'] = home_adv.yards_per_rush_attempt or 4.0
        features['home_adv_points_trend'] = home_adv.points_trend or 0.0
    else:
        features.update({
            'home_adv_yards_per_play': 5.5,
            'home_adv_yards_per_pass_attempt': 7.0,
            'home_adv_yards_per_rush_attempt': 4.0,
            'home_adv_points_trend': 0.0
        })

    if away_adv:
        features['away_adv_yards_per_play'] = away_adv.yards_per_play or 5.5
        features['away_adv_yards_per_pass_attempt'] = away_adv.yards_per_pass_attempt or 7.0
        features['away_adv_yards_per_rush_attempt'] = away_adv.yards_per_rush_attempt or 4.0
        features['away_adv_points_trend'] = away_adv.points_trend or 0.0
    else:
        features.update({
            'away_adv_yards_per_play': 5.5,
            'away_adv_yards_per_pass_attempt': 7.0,
            'away_adv_yards_per_rush_attempt': 4.0,
            'away_adv_points_trend': 0.0
        })

    # Injury features (from database)
    if home_injury:
        features['home_qb_out'] = home_injury.qb_out or 0
        features['home_total_impact'] = home_injury.total_impact_score or 0.0
        features['home_offensive_impact'] = home_injury.offensive_impact or 0.0
        features['home_defensive_impact'] = home_injury.defensive_impact or 0.0
    else:
        features.update({
            'home_qb_out': 0,
            'home_total_impact': 0.0,
            'home_offensive_impact': 0.0,
            'home_defensive_impact': 0.0
        })

    if away_injury:
        features['away_qb_out'] = away_injury.qb_out or 0
        features['away_total_impact'] = away_injury.total_impact_score or 0.0
        features['away_offensive_impact'] = away_injury.offensive_impact or 0.0
        features['away_defensive_impact'] = away_injury.defensive_impact or 0.0
    else:
        features.update({
            'away_qb_out': 0,
            'away_total_impact': 0.0,
            'away_offensive_impact': 0.0,
            'away_defensive_impact': 0.0
        })

    # Real-time injury scores (from injury_scoring.py)
    # Get team abbreviations for injury lookup
    home_team_obj = db.query(Team).filter(Team.id == game.home_team_id).first()
    away_team_obj = db.query(Team).filter(Team.id == game.away_team_id).first()

    if INJURY_SCORES_AVAILABLE and home_team_obj and away_team_obj:
        try:
            injury_scores = get_latest_injury_scores()
            features['home_injury_score'] = get_team_injury_score(home_team_obj.team_abbr, injury_scores)
            features['away_injury_score'] = get_team_injury_score(away_team_obj.team_abbr, injury_scores)
            features['injury_differential'] = features['home_injury_score'] - features['away_injury_score']
        except:
            # Fallback to 0 if injury scores unavailable
            features['home_injury_score'] = 0.0
            features['away_injury_score'] = 0.0
            features['injury_differential'] = 0.0
    else:
        features['home_injury_score'] = 0.0
        features['away_injury_score'] = 0.0
        features['injury_differential'] = 0.0

    # Days of rest
    features['home_days_rest'] = calculate_days_rest(db, game.home_team_id, game.game_date)
    features['away_days_rest'] = calculate_days_rest(db, game.away_team_id, game.game_date)

    # Recent performance (last 3 games)
    home_recent = calculate_recent_performance(db, game.home_team_id, game.game_date, 3)
    away_recent = calculate_recent_performance(db, game.away_team_id, game.game_date, 3)

    features['home_last_3_win_pct'] = home_recent['win_pct']
    features['home_avg_margin'] = home_recent['avg_margin']
    features['away_last_3_win_pct'] = away_recent['win_pct']
    features['away_avg_margin'] = away_recent['avg_margin']

    # Get team info for situational features
    home_team = db.query(Team).filter(Team.id == game.home_team_id).first()
    away_team = db.query(Team).filter(Team.id == game.away_team_id).first()

    # Situational features
    if home_team and away_team:
        features['divisional_game'] = 1 if home_team.division == away_team.division else 0
        features['conference_game'] = 1 if home_team.conference == away_team.conference else 0
    else:
        features['divisional_game'] = 0
        features['conference_game'] = 0

    # Prime time (approximate based on day of week)
    day_of_week = game.game_date.weekday() if hasattr(game.game_date, 'weekday') else 6
    features['prime_time'] = 1 if day_of_week in [0, 3] else 0  # Monday or Thursday

    # Stadium and weather features
    stadium = db.query(Stadium).filter(Stadium.stadium_name == game.stadium).first()

    if stadium:
        features['is_dome'] = 1 if stadium.stadium_type == 'Dome' else 0
        features['is_outdoor'] = 1 if stadium.stadium_type == 'Outdoor' else 0
        features['is_retractable'] = 1 if stadium.stadium_type == 'Retractable' else 0
        features['altitude_factor'] = (stadium.elevation_feet or 0) / 5280.0
        features['scoring_factor'] = stadium.scoring_factor or 1.0
        features['home_field_advantage_points'] = stadium.home_field_advantage_points or 0.0
        features['passing_factor'] = stadium.passing_factor or 1.0
        features['rushing_factor'] = stadium.rushing_factor or 1.0
    else:
        features.update({
            'is_dome': 0, 'is_outdoor': 1, 'is_retractable': 0,
            'altitude_factor': 0.0, 'scoring_factor': 1.0,
            'home_field_advantage_points': 0.0,
            'passing_factor': 1.0, 'rushing_factor': 1.0
        })

    # Weather features
    if game.weather and isinstance(game.weather, dict):
        temp = game.weather.get('temperature')
        wind = game.weather.get('wind_speed', 0)
        precip = game.weather.get('precipitation', 0)

        features['temperature'] = temp if temp is not None else 70.0
        features['wind_speed'] = wind
        features['precipitation'] = precip
        features['is_bad_weather'] = 1 if (temp and temp < 32) or wind > 15 or precip > 0 else 0
    else:
        features.update({
            'temperature': 70.0,
            'wind_speed': 5.0,
            'precipitation': 0.0,
            'is_bad_weather': 0
        })

    # For dome games, override weather
    if features.get('is_dome') == 1:
        features.update({
            'temperature': 70.0,
            'wind_speed': 0.0,
            'precipitation': 0.0,
            'is_bad_weather': 0
        })

    # Ensure all required features are present (fill missing with 0)
    for feature_name in required_features:
        if feature_name not in features:
            features[feature_name] = 0
            logger.warning(f"Feature '{feature_name}' missing for game {game.game_id}, using default value 0")

    return features


def generate_predictions(model, games, elo_ratings, db: Session, required_features):
    """
    Generate spread predictions for upcoming games.

    Args:
        model: Trained spread prediction model
        games: List of Game objects
        elo_ratings: Dictionary of current ELO ratings
        db: Database session
        required_features: List of feature names

    Returns:
        DataFrame with predictions
    """
    logger.info(f"Generating spread predictions for {len(games)} games...")

    predictions = []

    for game in games:
        # Get team names
        home_team = db.query(Team).filter(Team.id == game.home_team_id).first()
        away_team = db.query(Team).filter(Team.id == game.away_team_id).first()

        if not home_team or not away_team:
            logger.warning(f"Skipping game {game.game_id}: teams not found")
            continue

        # Prepare features
        features = prepare_game_features(game, elo_ratings, db, required_features)

        # Create feature vector in correct order
        X = np.array([[features.get(f, 0) for f in required_features]])

        # Make prediction
        try:
            pred_cover = int(model.predict(X)[0])
            probabilities = model.predict_proba(X)[0]
            prob_home_covers = float(probabilities[1])
            prob_away_covers = float(probabilities[0])
            confidence = float(max(prob_home_covers, prob_away_covers))
        except Exception as e:
            logger.error(f"Prediction error for game {game.game_id}: {e}")
            continue

        # Determine recommended team and their spread
        if pred_cover == 1:
            # Betting on home team
            recommended_team = home_team.team_abbr
            recommended_spread = game.home_spread if game.home_spread else 0
        else:
            # Betting on away team (inverse of home spread)
            recommended_team = away_team.team_abbr
            recommended_spread = -game.home_spread if game.home_spread else 0

        predictions.append({
            'away_team': away_team.team_abbr,
            'away_spread': -game.home_spread if game.home_spread else 'N/A',
            'home_team': home_team.team_abbr,
            'home_spread': game.home_spread if game.home_spread else 'N/A',
            'recommendation': f"{recommended_team} ({recommended_spread:+.1f})" if game.home_spread else recommended_team,
            'confidence': f"{confidence * 100:.1f}%"
        })

    predictions_df = pd.DataFrame(predictions)
    logger.success(f"Generated {len(predictions_df)} predictions")

    return predictions_df


def save_predictions(predictions_df, output_dir='output', week=None, season=None):
    """
    Save predictions to CSV file.

    Args:
        predictions_df: DataFrame with predictions
        output_dir: Directory to save output files
        week: Week number (optional)
        season: Season year (optional)

    Returns:
        Path to saved file
    """
    os.makedirs(output_dir, exist_ok=True)

    if len(predictions_df) > 0:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        if week and season:
            filename = f"spread_predictions_week{week}_{season}_{timestamp}.csv"
        else:
            filename = f"spread_predictions_{timestamp}.csv"

        filepath = os.path.join(output_dir, filename)

        predictions_df.to_csv(filepath, index=False)
        logger.success(f"Predictions saved to {filepath}")

        return filepath
    else:
        logger.warning("No predictions to save")
        return None


def display_predictions(predictions_df):
    """Display predictions in a formatted table."""
    if len(predictions_df) == 0:
        logger.warning("No predictions to display")
        return

    print("\n" + "=" * 100)
    print("NFL SPREAD PREDICTIONS")
    print("=" * 100)

    for _, row in predictions_df.iterrows():
        print(f"\n{row['away_team']} @ {row['home_team']}")
        print(f"  Home: {row['home_team']} ({row['home_spread']})")
        print(f"  Away: {row['away_team']} ({row['away_spread']})")
        print(f"  Recommendation: {row['recommendation']}")
        print(f"  Confidence: {row['confidence']}")

    print("\n" + "=" * 100)
    print(f"Total Predictions: {len(predictions_df)}")
    print("=" * 100 + "\n")


def main(week=None, season=None):
    """Main prediction pipeline for live spread predictions."""
    logger.info("=" * 60)
    logger.info("LIVE NFL SPREAD PREDICTIONS")
    logger.info("=" * 60)

    # Step 1: Fetch latest odds from Pinnacle
    logger.info("Step 1: Fetching latest odds from Pinnacle...")
    try:
        from src.data_collection.collect_bet365_odds import fetch_pinnacle_odds, update_game_odds

        # Connect to database for odds update
        db_odds = SessionLocal()
        try:
            odds_data = fetch_pinnacle_odds()
            if odds_data:
                updated_count = update_game_odds(db_odds, odds_data)
                logger.success(f"Updated {updated_count} games with latest Pinnacle odds")
            else:
                logger.warning("No odds data fetched, continuing with existing spreads in database")
        finally:
            db_odds.close()
    except Exception as e:
        logger.warning(f"Could not fetch live odds: {e}")
        logger.info("Continuing with existing spreads in database...")

    # Step 2: Load model
    logger.info("Step 2: Loading prediction model...")
    model, required_features = load_spread_model()

    # Step 3: Connect to database
    db = SessionLocal()

    try:
        # Get upcoming games
        logger.info("Step 3: Fetching upcoming games...")
        games = get_upcoming_games(db, specific_week=week, specific_season=season)

        if not games:
            logger.warning("No upcoming games found")
            return

        # Step 4: Calculate ELO ratings
        logger.info("Step 4: Calculating ELO ratings...")
        elo_ratings = calculate_elo_ratings(db)

        # Step 5: Generate predictions
        logger.info("Step 5: Generating predictions...")
        predictions = generate_predictions(model, games, elo_ratings, db, required_features)

        # Step 6: Display predictions
        logger.info("Step 6: Displaying results...")
        display_predictions(predictions)

        # Get week and season from first game for filename
        pred_week = games[0].week if games else None
        pred_season = games[0].season if games else None

        # Step 7: Save to file
        logger.info("Step 7: Saving predictions...")
        save_predictions(predictions, week=pred_week, season=pred_season)

    except Exception as e:
        logger.error(f"Error in prediction pipeline: {e}")
        raise
    finally:
        db.close()

    logger.info("=" * 60)
    logger.info("PREDICTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Live NFL Spread Predictions')
    parser.add_argument('--week', type=int, help='Specific week number')
    parser.add_argument('--season', type=int, help='Specific season (e.g., 2025)')

    args = parser.parse_args()

    main(week=args.week, season=args.season)
