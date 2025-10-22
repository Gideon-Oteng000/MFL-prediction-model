"""
Add injury tracking tables to database.
"""
from src.database.connection import engine, Base
from src.models.nfl_models import PlayerInjury, TeamInjuryReport
from loguru import logger

def add_injury_tables():
    """Create injury tracking tables."""
    logger.info("Adding injury tracking tables to database...")

    try:
        # Create tables
        Base.metadata.create_all(bind=engine, tables=[
            PlayerInjury.__table__,
            TeamInjuryReport.__table__
        ])

        logger.success("Injury tracking tables created successfully!")
        logger.info("  - player_injuries")
        logger.info("  - team_injury_reports")

    except Exception as e:
        logger.error(f"Error creating tables: {e}")
        raise

if __name__ == "__main__":
    add_injury_tables()
