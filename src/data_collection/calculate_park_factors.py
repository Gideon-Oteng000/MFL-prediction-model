"""
Calculate park factors for NFL stadiums based on historical scoring data.
Park factors show how much a stadium affects scoring relative to league average.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Stadium, Team
from loguru import logger


def calculate_league_averages(db: Session, seasons):
    """Calculate league-wide scoring averages."""
    logger.info(f"Calculating league averages for seasons: {seasons}")

    games = db.query(Game).filter(
        and_(
            Game.season.in_(seasons),
            Game.is_finished == True,
            Game.home_score.isnot(None),
            Game.away_score.isnot(None)
        )
    ).all()

    if not games:
        logger.error("No games found for park factor calculation")
        return None

    total_points = []
    home_points = []
    away_points = []

    for game in games:
        total_points.append(game.home_score + game.away_score)
        home_points.append(game.home_score)
        away_points.append(game.away_score)

    averages = {
        'avg_total_points': np.mean(total_points),
        'avg_home_points': np.mean(home_points),
        'avg_away_points': np.mean(away_points),
        'total_games': len(games)
    }

    logger.info(f"League averages: {averages['avg_total_points']:.2f} total points per game")
    return averages


def calculate_stadium_scoring(db: Session, stadium_name, seasons):
    """Calculate scoring statistics for a specific stadium."""
    games = db.query(Game).filter(
        and_(
            Game.stadium == stadium_name,
            Game.season.in_(seasons),
            Game.is_finished == True,
            Game.home_score.isnot(None),
            Game.away_score.isnot(None)
        )
    ).all()

    if not games:
        return None

    total_points = []
    home_points = []
    away_points = []
    home_wins = 0

    for game in games:
        total_points.append(game.home_score + game.away_score)
        home_points.append(game.home_score)
        away_points.append(game.away_score)
        if game.home_score > game.away_score:
            home_wins += 1

    return {
        'games_played': len(games),
        'avg_total_points': np.mean(total_points),
        'avg_home_points': np.mean(home_points),
        'avg_away_points': np.mean(away_points),
        'home_win_pct': home_wins / len(games) if games else 0.5,
        'std_total_points': np.std(total_points)
    }


def calculate_park_factors(db: Session, seasons=None):
    """
    Calculate park factors for all stadiums.
    Park factor = (Stadium avg points / League avg points)
    > 1.0 = Higher scoring (hitter's park)
    < 1.0 = Lower scoring (pitcher's park)
    """
    if seasons is None:
        # Use last 3 seasons by default
        current_year = pd.Timestamp.now().year
        seasons = [current_year - 3, current_year - 2, current_year - 1, current_year]

    logger.info("=" * 60)
    logger.info("CALCULATING PARK FACTORS")
    logger.info(f"Using seasons: {seasons}")
    logger.info("=" * 60)

    # Get league averages
    league_avg = calculate_league_averages(db, seasons)

    if not league_avg:
        logger.error("Could not calculate league averages")
        return

    # Get all stadiums
    stadiums = db.query(Stadium).all()
    logger.info(f"Calculating factors for {len(stadiums)} stadiums...")

    updated_count = 0

    for stadium in stadiums:
        logger.info(f"\nProcessing: {stadium.stadium_name}")

        # Calculate stadium stats
        stadium_stats = calculate_stadium_scoring(db, stadium.stadium_name, seasons)

        if not stadium_stats:
            logger.warning(f"  No game data found for {stadium.stadium_name}")
            continue

        if stadium_stats['games_played'] < 5:
            logger.warning(f"  Only {stadium_stats['games_played']} games - using defaults")
            continue

        # Calculate park factors
        scoring_factor = stadium_stats['avg_total_points'] / league_avg['avg_total_points']

        # Home field advantage (points above league average for home team)
        home_field_advantage = stadium_stats['avg_home_points'] - league_avg['avg_home_points']

        # Passing and rushing factors (approximate based on total scoring)
        # Higher scoring stadiums tend to favor passing
        passing_factor = 1.0 + (scoring_factor - 1.0) * 0.6  # Passing correlates more with total scoring
        rushing_factor = 1.0 + (scoring_factor - 1.0) * 0.4  # Rushing correlates less

        # Weather impact for outdoor stadiums (cold weather reduces scoring)
        weather_impact_cold = 0.0
        weather_impact_wind = 0.0

        if stadium.stadium_type == "Outdoor":
            # Cold weather stadiums (Green Bay, Buffalo, Chicago, etc.)
            if stadium.state in ['WI', 'NY', 'IL', 'PA', 'OH', 'NJ', 'MA', 'CO', 'MO']:
                weather_impact_cold = -2.0  # -2 points in cold weather games
                weather_impact_wind = -1.5  # -1.5 points in windy conditions

        # Update stadium (convert numpy types to Python types)
        stadium.scoring_factor = float(round(scoring_factor, 3))
        stadium.home_field_advantage_points = float(round(home_field_advantage, 2))
        stadium.passing_factor = float(round(passing_factor, 3))
        stadium.rushing_factor = float(round(rushing_factor, 3))
        stadium.weather_impact_cold = float(round(weather_impact_cold, 2))
        stadium.weather_impact_wind = float(round(weather_impact_wind, 2))

        logger.info(f"  Games: {stadium_stats['games_played']}")
        logger.info(f"  Avg Total Points: {stadium_stats['avg_total_points']:.1f} (League: {league_avg['avg_total_points']:.1f})")
        logger.info(f"  Scoring Factor: {scoring_factor:.3f}")
        logger.info(f"  Home Advantage: {home_field_advantage:+.2f} points")
        logger.info(f"  Passing Factor: {passing_factor:.3f}")
        logger.info(f"  Type: {stadium.stadium_type}, Altitude: {stadium.elevation_feet}ft")

        updated_count += 1

    db.commit()

    logger.success(f"\nUpdated park factors for {updated_count} stadiums")
    logger.info("=" * 60)

    # Print summary
    print_park_factor_summary(db)


def print_park_factor_summary(db: Session):
    """Print summary of park factors."""
    stadiums = db.query(Stadium).order_by(Stadium.scoring_factor.desc()).all()

    print("\n" + "=" * 80)
    print("PARK FACTORS SUMMARY (Highest to Lowest Scoring)")
    print("=" * 80)
    print(f"{'Stadium':<30} {'Type':<12} {'Scoring':<8} {'HFA':<8} {'Pass':<8} {'Alt(ft)':<8}")
    print("-" * 80)

    for stadium in stadiums:
        if stadium.scoring_factor and stadium.scoring_factor != 1.0:
            print(f"{stadium.stadium_name[:29]:<30} "
                  f"{stadium.stadium_type:<12} "
                  f"{stadium.scoring_factor:<8.3f} "
                  f"{stadium.home_field_advantage_points:+7.2f} "
                  f"{stadium.passing_factor:<8.3f} "
                  f"{stadium.elevation_feet:<8}")

    print("=" * 80)


def main(seasons=None):
    """Main park factor calculation pipeline."""
    db = SessionLocal()

    try:
        calculate_park_factors(db, seasons)

    except Exception as e:
        logger.error(f"Error calculating park factors: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    # Use last 3 seasons for calculation
    current_year = pd.Timestamp.now().year
    seasons = [2021, 2022, 2023, 2024]
    main(seasons=seasons)
