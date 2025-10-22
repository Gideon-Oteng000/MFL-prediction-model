"""
Collect and store NFL team statistics.
"""
import nfl_data_py as nfl
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import TeamStats, Team
from loguru import logger


def get_weekly_stats_data(years):
    """
    Fetch weekly team statistics for specified years.

    Args:
        years: List of years to fetch (e.g., [2020, 2021, 2022])
    """
    logger.info(f"Fetching weekly stats for years: {years}")
    try:
        stats = nfl.import_weekly_data(years)
        return stats
    except Exception as e:
        logger.warning(f"Error fetching weekly stats for years {years}: {e}")
        # Try fetching year by year to identify which year is causing issues
        all_stats = []
        for year in years:
            try:
                logger.info(f"Trying to fetch data for year {year}...")
                year_stats = nfl.import_weekly_data([year])
                all_stats.append(year_stats)
                logger.success(f"Successfully fetched data for year {year}")
            except Exception as year_error:
                logger.warning(f"Skipping year {year}: {year_error}")
                continue

        if all_stats:
            import pandas as pd
            return pd.concat(all_stats, ignore_index=True)
        else:
            raise Exception("No stats data could be fetched for any year")


def aggregate_team_stats(stats_df):
    """
    Aggregate player stats by team and week.

    Args:
        stats_df: DataFrame with weekly player stats
    """
    logger.info("Aggregating stats by team and week...")

    # Group by season, week, and team
    team_stats = stats_df.groupby(['season', 'week', 'recent_team']).agg({
        'passing_yards': 'sum',
        'rushing_yards': 'sum',
        'interceptions': 'sum',
        'sacks': 'sum',
        'fantasy_points': 'sum',
    }).reset_index()

    team_stats.rename(columns={'recent_team': 'team_abbr'}, inplace=True)

    return team_stats


def get_seasonal_stats_data(years):
    """
    Fetch seasonal team statistics.

    Args:
        years: List of years to fetch
    """
    logger.info(f"Fetching seasonal stats for years: {years}")
    try:
        # Import seasonal team stats
        stats = nfl.import_seasonal_data(years)
        return stats
    except Exception as e:
        logger.warning(f"Error fetching seasonal stats: {e}")
        return None


def store_team_stats(db: Session, stats_df):
    """Store aggregated team statistics in the database."""
    logger.info(f"Storing team statistics in database...")

    stored_count = 0
    updated_count = 0
    skipped_count = 0

    for _, row in stats_df.iterrows():
        # Get team from database
        team = db.query(Team).filter(Team.team_abbr == row['team_abbr']).first()

        if not team:
            logger.warning(f"Team not found: {row['team_abbr']}")
            skipped_count += 1
            continue

        # Check if stats already exist
        existing_stats = db.query(TeamStats).filter(
            TeamStats.team_id == team.id,
            TeamStats.season == row['season'],
            TeamStats.week == row['week']
        ).first()

        if existing_stats:
            # Update existing stats
            existing_stats.passing_yards = row.get('passing_yards', 0)
            existing_stats.rushing_yards = row.get('rushing_yards', 0)
            existing_stats.total_yards = row.get('passing_yards', 0) + row.get('rushing_yards', 0)
            existing_stats.interceptions = row.get('interceptions', 0)
            existing_stats.sacks = row.get('sacks', 0)
            updated_count += 1
        else:
            # Create new stats entry
            stats = TeamStats(
                team_id=team.id,
                season=row['season'],
                week=row['week'],
                passing_yards=row.get('passing_yards', 0),
                rushing_yards=row.get('rushing_yards', 0),
                total_yards=row.get('passing_yards', 0) + row.get('rushing_yards', 0),
                interceptions=row.get('interceptions', 0),
                sacks=row.get('sacks', 0)
            )
            db.add(stats)
            stored_count += 1

        # Commit in batches
        if (stored_count + updated_count) % 100 == 0:
            db.commit()
            logger.info(f"Progress: {stored_count} new, {updated_count} updated")

    db.commit()
    logger.info(f"Team stats stored: {stored_count} new, {updated_count} updated, {skipped_count} skipped")
    return stored_count, updated_count, skipped_count


def collect_and_store_stats(years):
    """
    Main function to collect and store team statistics.

    Args:
        years: List of years to fetch (e.g., [2020, 2021, 2022])
    """
    db = SessionLocal()
    try:
        # Get weekly player stats
        weekly_stats = get_weekly_stats_data(years)

        # Aggregate by team
        team_stats = aggregate_team_stats(weekly_stats)

        # Store in database
        stored, updated, skipped = store_team_stats(db, team_stats)

        logger.success(f"Stats collection complete: {stored} new, {updated} updated, {skipped} skipped")
        return stored, updated, skipped
    except Exception as e:
        logger.error(f"Error collecting stats: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    # Collect last 3 seasons by default
    from datetime import datetime
    current_year = datetime.now().year
    years = list(range(current_year - 3, current_year + 1))
    collect_and_store_stats(years)
