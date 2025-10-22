"""
Main data collection script for NFL Prediction Model.
This script orchestrates the collection of all historical NFL data.
"""
import argparse
from datetime import datetime
from loguru import logger
from src.data_collection.collect_teams import collect_and_store_teams
from src.data_collection.collect_games import collect_and_store_games
from src.data_collection.collect_stats import collect_and_store_stats


def setup_logger():
    """Configure logger for data collection."""
    logger.add(
        "logs/data_collection_{time}.log",
        rotation="500 MB",
        retention="10 days",
        level="INFO"
    )


def collect_all_data(years=None, include_current=True):
    """
    Collect all NFL data (teams, games, stats).

    Args:
        years: List of years to collect. If None, defaults to last 5 years.
        include_current: Whether to include current year.
    """
    if years is None:
        current_year = datetime.now().year
        if include_current:
            years = list(range(current_year - 4, current_year + 1))
        else:
            years = list(range(current_year - 5, current_year))

    logger.info("=" * 60)
    logger.info("NFL Data Collection Started")
    logger.info(f"Years to collect: {years}")
    logger.info("=" * 60)

    try:
        # Step 1: Collect Teams
        logger.info("\n[STEP 1/3] Collecting Teams...")
        teams_new, teams_updated = collect_and_store_teams()
        logger.success(f"Teams: {teams_new} new, {teams_updated} updated\n")

        # Step 2: Collect Games
        logger.info("[STEP 2/3] Collecting Games...")
        games_new, games_updated, games_skipped = collect_and_store_games(years)
        logger.success(f"Games: {games_new} new, {games_updated} updated, {games_skipped} skipped\n")

        # Step 3: Collect Team Stats
        logger.info("[STEP 3/3] Collecting Team Statistics...")
        stats_new, stats_updated, stats_skipped = collect_and_store_stats(years)
        logger.success(f"Stats: {stats_new} new, {stats_updated} updated, {stats_skipped} skipped\n")

        # Summary
        logger.info("=" * 60)
        logger.info("Data Collection Complete!")
        logger.info("=" * 60)
        logger.info(f"Teams:  {teams_new} new, {teams_updated} updated")
        logger.info(f"Games:  {games_new} new, {games_updated} updated")
        logger.info(f"Stats:  {stats_new} new, {stats_updated} updated")
        logger.info("=" * 60)

        return {
            'teams': {'new': teams_new, 'updated': teams_updated},
            'games': {'new': games_new, 'updated': games_updated, 'skipped': games_skipped},
            'stats': {'new': stats_new, 'updated': stats_updated, 'skipped': stats_skipped}
        }

    except Exception as e:
        logger.error(f"Data collection failed: {e}")
        raise


def main():
    """Main entry point for data collection."""
    parser = argparse.ArgumentParser(
        description='Collect historical NFL data for prediction model'
    )
    parser.add_argument(
        '--years',
        type=int,
        nargs='+',
        help='Specific years to collect (e.g., --years 2020 2021 2022)'
    )
    parser.add_argument(
        '--start-year',
        type=int,
        help='Start year for data collection'
    )
    parser.add_argument(
        '--end-year',
        type=int,
        help='End year for data collection'
    )
    parser.add_argument(
        '--exclude-current',
        action='store_true',
        help='Exclude current year from collection'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logger()

    # Determine years to collect
    years = None
    if args.years:
        years = args.years
    elif args.start_year and args.end_year:
        years = list(range(args.start_year, args.end_year + 1))
    elif args.start_year:
        current_year = datetime.now().year
        years = list(range(args.start_year, current_year + 1))

    include_current = not args.exclude_current

    # Run collection
    try:
        results = collect_all_data(years, include_current)
        logger.success("All data collected successfully!")
        return 0
    except Exception as e:
        logger.error(f"Collection failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
