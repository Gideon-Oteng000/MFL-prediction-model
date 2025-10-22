"""
Predict upcoming NFL games using trained model.
"""
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats, Prediction, TeamInjuryReport, Stadium
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# Import injury scoring module
try:
    from injury_scoring import get_latest_injury_scores, get_team_injury_score
    INJURY_SCORES_AVAILABLE = True
except ImportError:
    INJURY_SCORES_AVAILABLE = False


def load_model(model_path='models/best_model_Enhanced.pkl'):
    """Load the trained model."""
    logger.info(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    logger.success("Model loaded successfully")
    return model


def get_upcoming_games(db: Session, specific_week=None, specific_season=None):
    """Get upcoming games from database for current week only."""
    logger.info(f"Fetching upcoming games...")

    # Get current date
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
        # Get the next upcoming week's games (unfinished games closest to today)
        # First, find the earliest unfinished game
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
    """Calculate current ELO ratings for all teams."""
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
    # Get stats from previous week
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
    """Get injury report for the given week (injury reports are for the game week)."""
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
    return 7  # Default to 7 days if no previous game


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


def prepare_game_features(game, elo_ratings, db: Session):
    """Prepare ALL enhanced features for a single game."""
    features = {}

    # ELO ratings
    features['home_elo'] = elo_ratings.get(game.home_team_id, 1500)
    features['away_elo'] = elo_ratings.get(game.away_team_id, 1500)
    features['elo_diff'] = features['home_elo'] - features['away_elo']

    # Spread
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
        features['home_wins'] = 0
        features['home_losses'] = 0
        features['home_home_wins'] = 0
        features['home_home_losses'] = 0
        features['home_turnover_differential'] = 0
        features['home_yards_allowed'] = 350
        features['home_points_allowed'] = 22
        features['home_third_down_pct'] = 0.40
        features['home_red_zone_pct'] = 0.55
        features['home_qb_rating'] = 85.0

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
        features['away_wins'] = 0
        features['away_losses'] = 0
        features['away_away_wins'] = 0
        features['away_away_losses'] = 0
        features['away_turnover_differential'] = 0
        features['away_yards_allowed'] = 350
        features['away_points_allowed'] = 22
        features['away_third_down_pct'] = 0.40
        features['away_red_zone_pct'] = 0.55
        features['away_qb_rating'] = 85.0

    # Advanced stats
    if home_adv:
        features['home_adv_yards_per_play'] = home_adv.yards_per_play or 5.5
        features['home_adv_yards_per_pass_attempt'] = home_adv.yards_per_pass_attempt or 7.0
        features['home_adv_yards_per_rush_attempt'] = home_adv.yards_per_rush_attempt or 4.0
        features['home_adv_points_trend'] = home_adv.points_trend or 0.0
    else:
        features['home_adv_yards_per_play'] = 5.5
        features['home_adv_yards_per_pass_attempt'] = 7.0
        features['home_adv_yards_per_rush_attempt'] = 4.0
        features['home_adv_points_trend'] = 0.0

    if away_adv:
        features['away_adv_yards_per_play'] = away_adv.yards_per_play or 5.5
        features['away_adv_yards_per_pass_attempt'] = away_adv.yards_per_pass_attempt or 7.0
        features['away_adv_yards_per_rush_attempt'] = away_adv.yards_per_rush_attempt or 4.0
        features['away_adv_points_trend'] = away_adv.points_trend or 0.0
    else:
        features['away_adv_yards_per_play'] = 5.5
        features['away_adv_yards_per_pass_attempt'] = 7.0
        features['away_adv_yards_per_rush_attempt'] = 4.0
        features['away_adv_points_trend'] = 0.0

    # Injury features (from database)
    if home_injury:
        features['home_qb_out'] = home_injury.qb_out or 0
        features['home_total_impact'] = home_injury.total_impact_score or 0.0
        features['home_offensive_impact'] = home_injury.offensive_impact or 0.0
        features['home_defensive_impact'] = home_injury.defensive_impact or 0.0
    else:
        features['home_qb_out'] = 0
        features['home_total_impact'] = 0.0
        features['home_offensive_impact'] = 0.0
        features['home_defensive_impact'] = 0.0

    if away_injury:
        features['away_qb_out'] = away_injury.qb_out or 0
        features['away_total_impact'] = away_injury.total_impact_score or 0.0
        features['away_offensive_impact'] = away_injury.offensive_impact or 0.0
        features['away_defensive_impact'] = away_injury.defensive_impact or 0.0
    else:
        features['away_qb_out'] = 0
        features['away_total_impact'] = 0.0
        features['away_offensive_impact'] = 0.0
        features['away_defensive_impact'] = 0.0

    # Real-time depth-aware injury scores (from team_injury_impact_weekX.csv)
    # Get team abbreviations for injury lookup
    home_team_obj = db.query(Team).filter(Team.id == game.home_team_id).first()
    away_team_obj = db.query(Team).filter(Team.id == game.away_team_id).first()

    if home_team_obj and away_team_obj:
        try:
            # Try to load depth-aware injury scores first
            import glob
            from pathlib import Path

            processed_dir = Path(__file__).parent.parent.parent / "data" / "processed"
            impact_files = sorted(processed_dir.glob("team_injury_impact_week*.csv"))

            if impact_files:
                # Load latest impact file
                import pandas as pd
                impact_df = pd.read_csv(impact_files[-1])
                injury_dict = dict(zip(impact_df['team'], impact_df['total_injury_impact']))

                features['home_injury_score'] = injury_dict.get(home_team_obj.team_abbr, 0.0)
                features['away_injury_score'] = injury_dict.get(away_team_obj.team_abbr, 0.0)
                features['injury_differential'] = features['home_injury_score'] - features['away_injury_score']
            elif INJURY_SCORES_AVAILABLE:
                # Fallback to legacy injury_scoring.py
                injury_scores = get_latest_injury_scores()
                features['home_injury_score'] = get_team_injury_score(home_team_obj.team_abbr, injury_scores)
                features['away_injury_score'] = get_team_injury_score(away_team_obj.team_abbr, injury_scores)
                features['injury_differential'] = features['home_injury_score'] - features['away_injury_score']
            else:
                features['home_injury_score'] = 0.0
                features['away_injury_score'] = 0.0
                features['injury_differential'] = 0.0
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
        # Stadium type
        features['is_dome'] = 1 if stadium.stadium_type == 'Dome' else 0
        features['is_outdoor'] = 1 if stadium.stadium_type == 'Outdoor' else 0
        features['is_retractable'] = 1 if stadium.stadium_type == 'Retractable' else 0

        # Altitude (normalized to 0-1, Denver is ~5280 ft)
        features['altitude_factor'] = (stadium.elevation_feet or 0) / 5280.0

        # Park factors
        features['scoring_factor'] = stadium.scoring_factor or 1.0
        features['home_field_advantage_points'] = stadium.home_field_advantage_points or 0.0
        features['passing_factor'] = stadium.passing_factor or 1.0
        features['rushing_factor'] = stadium.rushing_factor or 1.0
    else:
        # Default values if stadium not found
        features['is_dome'] = 0
        features['is_outdoor'] = 1
        features['is_retractable'] = 0
        features['altitude_factor'] = 0.0
        features['scoring_factor'] = 1.0
        features['home_field_advantage_points'] = 0.0
        features['passing_factor'] = 1.0
        features['rushing_factor'] = 1.0

    # Weather features (extract from game.weather JSON)
    if game.weather and isinstance(game.weather, dict):
        temp = game.weather.get('temperature')
        wind = game.weather.get('wind_speed', 0)
        precip = game.weather.get('precipitation', 0)

        features['temperature'] = temp if temp is not None else 70.0
        features['wind_speed'] = wind
        features['precipitation'] = precip

        # Bad weather flag
        features['is_bad_weather'] = 1 if (temp and temp < 32) or wind > 15 or precip > 0 else 0
    else:
        # Default weather (neutral/typical conditions)
        features['temperature'] = 70.0
        features['wind_speed'] = 5.0
        features['precipitation'] = 0.0
        features['is_bad_weather'] = 0

    # For dome games, override weather to neutral
    if features['is_dome'] == 1:
        features['temperature'] = 70.0
        features['wind_speed'] = 0.0
        features['precipitation'] = 0.0
        features['is_bad_weather'] = 0

    return features


def predict_games(model, games, elo_ratings, db: Session):
    """Generate predictions for all games."""
    logger.info("Generating predictions...")

    predictions = []

    # Enhanced feature set with injury and stadium/weather features (64 features total)
    model_features = [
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

    for game in games:
        # Get team names
        home_team = db.query(Team).filter(Team.id == game.home_team_id).first()
        away_team = db.query(Team).filter(Team.id == game.away_team_id).first()

        if not home_team or not away_team:
            continue

        # Prepare features
        features = prepare_game_features(game, elo_ratings, db)

        # Create feature vector in correct order
        X = np.array([[features.get(f, 0) for f in model_features]])

        # Make prediction
        home_win_prob = float(model.predict_proba(X)[0][1])  # Convert numpy.float32 to Python float
        away_win_prob = 1.0 - home_win_prob
        predicted_winner = home_team.team_abbr if home_win_prob > 0.5 else away_team.team_abbr
        confidence = max(home_win_prob, away_win_prob)

        # Estimate scores based on league average and spread
        # League average is around 21 points per team
        home_expected_score = 21.0
        away_expected_score = 21.0

        # Adjust by spread (spread is from home team perspective)
        spread = features.get('home_spread', 0)
        home_expected_score += spread / 2
        away_expected_score -= spread / 2

        predictions.append({
            'game_id': game.game_id,
            'game_date': game.game_date,
            'season': game.season,
            'week': game.week,
            'away_team': away_team.team_abbr,
            'home_team': home_team.team_abbr,
            'away_win_prob': away_win_prob,
            'home_win_prob': home_win_prob,
            'predicted_winner': predicted_winner,
            'confidence': confidence,
            'home_spread': game.home_spread,
            'predicted_home_score': round(home_expected_score, 1),
            'predicted_away_score': round(away_expected_score, 1),
            'home_elo': features['home_elo'],
            'away_elo': features['away_elo'],
            'home_record': f"{features['home_wins']}-{features['home_losses']}",
            'away_record': f"{features['away_wins']}-{features['away_losses']}"
        })

    logger.success(f"Generated {len(predictions)} predictions")
    return predictions


def save_predictions_to_db(predictions, db: Session):
    """Save predictions to database."""
    logger.info("Saving predictions to database...")

    saved_count = 0
    for pred in predictions:
        # Get the game's internal database ID
        game = db.query(Game).filter(Game.game_id == pred['game_id']).first()

        if not game:
            logger.warning(f"Game {pred['game_id']} not found in database, skipping")
            continue

        # Check if prediction already exists for this game
        existing = db.query(Prediction).filter(
            Prediction.game_id == game.id
        ).first()

        if existing:
            # Update existing prediction
            existing.predicted_home_score = pred['predicted_home_score']
            existing.predicted_away_score = pred['predicted_away_score']
            existing.win_probability = pred['home_win_prob']
            existing.confidence_score = pred['confidence']
            existing.predicted_at = datetime.now()
            existing.model_version = "XGBoost_v1"
        else:
            # Create new prediction
            new_pred = Prediction(
                game_id=game.id,  # Use the database ID, not the string game_id
                model_version="XGBoost_v1",
                predicted_home_score=pred['predicted_home_score'],
                predicted_away_score=pred['predicted_away_score'],
                win_probability=pred['home_win_prob'],
                confidence_score=pred['confidence'],
                predicted_at=datetime.now()
            )
            db.add(new_pred)

        saved_count += 1

    db.commit()
    logger.success(f"Saved {saved_count} predictions to database")


def display_predictions(predictions):
    """Display predictions in a nice format."""
    if not predictions:
        logger.warning("No predictions to display")
        return

    df = pd.DataFrame(predictions)

    # Sort by date and confidence
    df = df.sort_values(['game_date', 'confidence'], ascending=[True, False])

    print("\n" + "=" * 80)
    print("NFL GAME PREDICTIONS")
    print("=" * 80)

    for _, row in df.iterrows():
        print(f"\n{row['away_team']} @ {row['home_team']}")
        print(f"  PREDICTION: {row['predicted_winner']} wins ({row['confidence']:.1%} confidence)")

    print("\n" + "=" * 80 + "\n")


def main(week=None, season=None):
    """Main prediction pipeline."""
    logger.info("=" * 60)
    logger.info("NFL GAME PREDICTION SYSTEM")
    logger.info("=" * 60)

    # Load model
    model = load_model()

    # Connect to database
    db = SessionLocal()

    try:
        # Calculate current ELO ratings
        elo_ratings = calculate_elo_ratings(db)

        # Get upcoming games
        upcoming_games = get_upcoming_games(db, specific_week=week, specific_season=season)

        if not upcoming_games:
            logger.warning("No upcoming games found")
            return

        # Generate predictions
        predictions = predict_games(model, upcoming_games, elo_ratings, db)

        # Display predictions
        display_predictions(predictions)

        # Save to database
        save_predictions_to_db(predictions, db)

        # Save to CSV in predictions folder
        import os
        os.makedirs('predictions', exist_ok=True)

        df = pd.DataFrame(predictions)

        # Create simplified CSV with only essential columns
        if len(df) > 0:
            # Get week and season info
            week_num = df.iloc[0]['week']
            season_num = df.iloc[0]['season']

            # Create simplified dataframe
            simple_df = df[['away_team', 'home_team', 'predicted_winner', 'confidence']].copy()
            simple_df['confidence'] = simple_df['confidence'].apply(lambda x: f"{x:.1%}")

            output_file = f"predictions/predictions_Week{week_num}_{season_num}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

            # Write with header comment showing week
            with open(output_file, 'w') as f:
                f.write(f"# NFL Predictions - Week {week_num}, Season {season_num}\n")
                simple_df.to_csv(f, index=False)

            logger.success(f"Predictions saved to {output_file}")
        else:
            logger.warning("No predictions to save")

    finally:
        db.close()

    logger.info("=" * 60)
    logger.info("PREDICTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    import sys

    # Parse command line arguments
    week = None
    season = None

    if len(sys.argv) > 1:
        # Usage: python predict_games.py [week] [season]
        # Example: python predict_games.py 6 2025
        try:
            week = int(sys.argv[1])
            if len(sys.argv) > 2:
                season = int(sys.argv[2])
        except ValueError:
            print("Usage: python predict_games.py [week] [season]")
            print("Example: python predict_games.py 6 2025")
            sys.exit(1)

    main(week=week, season=season)
