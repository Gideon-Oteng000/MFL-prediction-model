"""
Collect and store NFL game data.
"""
import nfl_data_py as nfl
import pandas as pd
from sqlalchemy.orm import Session
from datetime import datetime
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team
from loguru import logger


def safe_int(value):
    """Convert value to int, handling nan/None."""
    if pd.isna(value) or value is None:
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Convert value to float, handling nan/None."""
    if pd.isna(value) or value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def get_games_data(years):
    """
    Fetch NFL schedule/game data for specified years.

    Args:
        years: List of years to fetch (e.g., [2020, 2021, 2022])
    """
    logger.info(f"Fetching game data for years: {years}")
    games = nfl.import_schedules(years)
    return games


def store_games(db: Session, games_df):
    """Store games data in the database."""
    logger.info(f"Storing {len(games_df)} games in database...")

    stored_count = 0
    updated_count = 0
    skipped_count = 0

    for _, row in games_df.iterrows():
        # Get team IDs from database
        home_team = db.query(Team).filter(Team.team_abbr == row['home_team']).first()
        away_team = db.query(Team).filter(Team.team_abbr == row['away_team']).first()

        if not home_team or not away_team:
            logger.warning(f"Team not found for game {row.get('game_id', 'unknown')}")
            skipped_count += 1
            continue

        # Check if game already exists
        game_id = row.get('game_id', '')
        existing_game = db.query(Game).filter(Game.game_id == game_id).first()

        # Parse game date
        game_date = row.get('gameday')
        if isinstance(game_date, str):
            game_date = datetime.strptime(game_date, '%Y-%m-%d')

        # Convert scores and spreads safely
        home_score = safe_int(row.get('home_score'))
        away_score = safe_int(row.get('away_score'))

        # IMPORTANT: nfl_data_py's spread_line is from the AWAY team's perspective
        # We need to negate it to get the HOME team's spread (standard betting convention)
        # Example: spread_line = 3.0 means away team is +3 (underdog), so home team is -3 (favorite)
        spread_line_raw = safe_float(row.get('spread_line'))
        home_spread = -spread_line_raw if spread_line_raw is not None else None

        total_line = safe_float(row.get('total_line'))

        if existing_game:
            # Update existing game
            existing_game.home_score = home_score
            existing_game.away_score = away_score
            existing_game.is_finished = True if home_score is not None else False
            existing_game.stadium = row.get('stadium', '')
            existing_game.home_spread = home_spread
            existing_game.total_line = total_line
            updated_count += 1
        else:
            # Create new game
            game = Game(
                game_id=game_id,
                season=row.get('season', 0),
                week=row.get('week', 0),
                game_type=row.get('game_type', 'REG'),
                game_date=game_date,
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                home_score=home_score,
                away_score=away_score,
                is_finished=True if home_score is not None else False,
                stadium=row.get('stadium', ''),
                home_spread=home_spread,
                total_line=total_line
            )
            db.add(game)
            stored_count += 1

        # Commit in batches
        if (stored_count + updated_count) % 100 == 0:
            db.commit()
            logger.info(f"Progress: {stored_count} new, {updated_count} updated")

    db.commit()
    logger.info(f"Games stored: {stored_count} new, {updated_count} updated, {skipped_count} skipped")
    return stored_count, updated_count, skipped_count


def collect_and_store_games(years):
    """
    Main function to collect and store games.

    Args:
        years: List of years to fetch (e.g., [2020, 2021, 2022])
    """
    db = SessionLocal()
    try:
        games_df = get_games_data(years)
        stored, updated, skipped = store_games(db, games_df)
        logger.success(f"Game collection complete: {stored} new, {updated} updated, {skipped} skipped")
        return stored, updated, skipped
    except Exception as e:
        logger.error(f"Error collecting games: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    # Collect last 5 seasons by default
    current_year = datetime.now().year
    years = list(range(current_year - 5, current_year + 1))
    collect_and_store_games(years)
