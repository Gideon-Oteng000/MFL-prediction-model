"""
Collect and store NFL team data.
"""
import nfl_data_py as nfl
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Team
from loguru import logger


def get_teams_data():
    """Fetch NFL teams data."""
    logger.info("Fetching NFL teams data...")
    teams = nfl.import_team_desc()
    return teams


def store_teams(db: Session, teams_df):
    """Store teams data in the database."""
    logger.info(f"Storing {len(teams_df)} teams in database...")

    stored_count = 0
    updated_count = 0

    for _, row in teams_df.iterrows():
        # Check if team already exists
        existing_team = db.query(Team).filter(Team.team_abbr == row['team_abbr']).first()

        if existing_team:
            # Update existing team
            existing_team.team_name = row.get('team_name', '')
            existing_team.team_city = row.get('team_city', '')
            existing_team.conference = row.get('team_conf', '')
            existing_team.division = row.get('team_division', '')
            updated_count += 1
        else:
            # Create new team
            team = Team(
                team_abbr=row['team_abbr'],
                team_name=row.get('team_name', ''),
                team_city=row.get('team_city', ''),
                conference=row.get('team_conf', ''),
                division=row.get('team_division', '')
            )
            db.add(team)
            stored_count += 1

    db.commit()
    logger.info(f"Teams stored: {stored_count} new, {updated_count} updated")
    return stored_count, updated_count


def collect_and_store_teams():
    """Main function to collect and store teams."""
    db = SessionLocal()
    try:
        teams_df = get_teams_data()
        stored, updated = store_teams(db, teams_df)
        logger.success(f"Team collection complete: {stored} new, {updated} updated")
        return stored, updated
    except Exception as e:
        logger.error(f"Error collecting teams: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    collect_and_store_teams()
