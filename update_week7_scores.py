"""
Update Week 7 2025 scores from nfl_data_py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nfl_data_py as nfl
from src.database.connection import SessionLocal
from src.models.nfl_models import Game
from loguru import logger

# Fetch 2025 schedule
logger.info("Fetching 2025 schedule from nfl_data_py...")
schedule_2025 = nfl.import_schedules([2025])

# Filter for Week 7
week7 = schedule_2025[schedule_2025['week'] == 7].copy()

logger.info(f"Found {len(week7)} Week 7 games")

# Update database
db = SessionLocal()

try:
    updated_count = 0

    for _, row in week7.iterrows():
        game_id = row['game_id']

        # Find game in database
        game = db.query(Game).filter(Game.game_id == game_id).first()

        if game:
            # Update scores if available
            if row['home_score'] is not None and row['away_score'] is not None:
                game.home_score = int(row['home_score'])
                game.away_score = int(row['away_score'])
                game.is_finished = True

                logger.info(f"Updated {game_id}: {row['away_team']} {game.away_score} @ {row['home_team']} {game.home_score}")
                updated_count += 1
            else:
                logger.info(f"Skipped {game_id}: No scores available yet")
        else:
            logger.warning(f"Game not found: {game_id}")

    db.commit()
    logger.success(f"Updated {updated_count} Week 7 games with final scores")

except Exception as e:
    logger.error(f"Error: {e}")
    db.rollback()
    raise
finally:
    db.close()
