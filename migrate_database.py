"""
Add new columns to team_stats table for enhanced features.
"""
from sqlalchemy import text
from src.database.connection import engine
from loguru import logger


def migrate_database():
    """Add new columns to team_stats table."""
    logger.info("Starting database migration...")

    with engine.connect() as conn:
        # Add defensive stats columns
        migrations = [
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS passing_yards_allowed FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS rushing_yards_allowed FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS turnovers_forced INTEGER",

            # Add home/away split columns
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS home_wins INTEGER DEFAULT 0",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS home_losses INTEGER DEFAULT 0",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS away_wins INTEGER DEFAULT 0",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS away_losses INTEGER DEFAULT 0",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS points_scored_home FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS points_scored_away FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS points_allowed_home FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS points_allowed_away FLOAT",

            # Add efficiency stats columns
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_conversions INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_attempts INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_pct FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_defense_conversions INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_defense_attempts INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS third_down_defense_pct FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS red_zone_attempts INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS red_zone_scores INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS red_zone_pct FLOAT",

            # Add turnover differential
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS turnover_differential INTEGER",

            # Add time of possession
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS time_of_possession_seconds INTEGER",

            # Add QB stats
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_rating FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_completions INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_attempts INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_completion_pct FLOAT",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_touchdowns INTEGER",
            "ALTER TABLE team_stats ADD COLUMN IF NOT EXISTS qb_interceptions INTEGER",
        ]

        for migration in migrations:
            try:
                conn.execute(text(migration))
                conn.commit()
                logger.info(f"Executed: {migration[:80]}...")
            except Exception as e:
                logger.warning(f"Migration may have already been applied or error: {e}")
                conn.rollback()

        logger.success("Database migration completed!")


if __name__ == "__main__":
    migrate_database()
