"""
Collect missing but essential NFL features for enhanced prediction modeling.
"""
import nfl_data_py as nfl
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats
from loguru import logger


def collect_betting_lines(years):
    """Collect betting lines including moneylines and totals."""
    logger.info(f"Fetching betting lines for years: {years}")
    try:
        # import_sc_lines has moneylines and totals
        lines = nfl.import_sc_lines(years)
        logger.success(f"Collected {len(lines)} betting line records")
        return lines
    except Exception as e:
        logger.warning(f"Error fetching betting lines: {e}")
        return pd.DataFrame()


def collect_qb_stats(years):
    """Collect QB-specific statistics."""
    logger.info(f"Fetching QB stats for years: {years}")
    try:
        # Weekly data includes QB stats
        weekly = nfl.import_weekly_data(years)
        # Filter for QBs only
        qb_stats = weekly[weekly['position'] == 'QB'].copy()
        logger.success(f"Collected {len(qb_stats)} QB stat records")
        return qb_stats
    except Exception as e:
        logger.warning(f"Error fetching QB stats: {e}")
        return pd.DataFrame()


def collect_qbr_data(years):
    """Collect QBR ratings."""
    logger.info(f"Fetching QBR data for years: {years}")
    try:
        qbr = nfl.import_qbr(years)
        logger.success(f"Collected {len(qbr)} QBR records")
        return qbr
    except Exception as e:
        logger.warning(f"Error fetching QBR: {e}")
        return pd.DataFrame()


def collect_injuries(years):
    """Collect injury data."""
    logger.info(f"Fetching injury data for years: {years}")
    try:
        injuries = nfl.import_injuries(years)
        logger.success(f"Collected {len(injuries)} injury records")
        return injuries
    except Exception as e:
        logger.warning(f"Error fetching injuries: {e}")
        return pd.DataFrame()


def collect_depth_charts(years):
    """Collect depth charts to identify starting QBs."""
    logger.info(f"Fetching depth charts for years: {years}")
    try:
        depth = nfl.import_depth_charts(years)
        logger.success(f"Collected {len(depth)} depth chart records")
        return depth
    except Exception as e:
        logger.warning(f"Error fetching depth charts: {e}")
        return pd.DataFrame()


def collect_rosters(years):
    """Collect weekly rosters."""
    logger.info(f"Fetching rosters for years: {years}")
    try:
        rosters = nfl.import_weekly_rosters(years)
        logger.success(f"Collected {len(rosters)} roster records")
        return rosters
    except Exception as e:
        logger.warning(f"Error fetching rosters: {e}")
        return pd.DataFrame()


def collect_play_by_play(years):
    """Collect play-by-play data for environmental factors."""
    logger.info(f"Fetching play-by-play data for years: {years}")
    try:
        # PBP data includes weather, surface, roof info
        pbp = nfl.import_pbp_data(years, downcast=True)

        # Extract unique game-level info
        game_info = pbp.groupby('game_id').first()[[
            'surface', 'roof', 'temp', 'wind',
            'weather', 'stadium'
        ]].reset_index()

        logger.success(f"Collected environmental data for {len(game_info)} games")
        return game_info
    except Exception as e:
        logger.warning(f"Error fetching play-by-play: {e}")
        return pd.DataFrame()


def collect_ngs_data(years):
    """Collect Next Gen Stats."""
    logger.info(f"Fetching Next Gen Stats for years: {years}")
    try:
        ngs = nfl.import_ngs_data('passing', years)
        logger.success(f"Collected {len(ngs)} NGS records")
        return ngs
    except Exception as e:
        logger.warning(f"Error fetching NGS data: {e}")
        return pd.DataFrame()


def main(years=None):
    """Main collection function."""
    if years is None:
        current_year = datetime.now().year
        years = list(range(2010, current_year + 1))

    logger.info("=" * 60)
    logger.info("Collecting Missing NFL Features")
    logger.info(f"Years: {years}")
    logger.info("=" * 60)

    all_data = {}

    # Collect all available data
    logger.info("\n[1/8] Collecting betting lines...")
    all_data['betting_lines'] = collect_betting_lines(years)

    logger.info("\n[2/8] Collecting QB statistics...")
    all_data['qb_stats'] = collect_qb_stats(years)

    logger.info("\n[3/8] Collecting QBR ratings...")
    all_data['qbr'] = collect_qbr_data(years)

    logger.info("\n[4/8] Collecting injury data...")
    all_data['injuries'] = collect_injuries(years)

    logger.info("\n[5/8] Collecting depth charts...")
    all_data['depth_charts'] = collect_depth_charts(years)

    logger.info("\n[6/8] Collecting rosters...")
    all_data['rosters'] = collect_rosters(years)

    logger.info("\n[7/8] Collecting environmental data...")
    all_data['environmental'] = collect_play_by_play(years)

    logger.info("\n[8/8] Collecting Next Gen Stats...")
    all_data['ngs'] = collect_ngs_data(years)

    logger.info("\n" + "=" * 60)
    logger.info("Data Collection Summary")
    logger.info("=" * 60)
    for key, df in all_data.items():
        if isinstance(df, pd.DataFrame):
            logger.info(f"{key}: {len(df)} records")
        else:
            logger.info(f"{key}: No data")

    return all_data


if __name__ == "__main__":
    # Test with recent years first
    test_years = [2021, 2022, 2023, 2024]
    data = main(test_years)

    # Save raw data
    logger.info("\nSaving raw data files...")
    for name, df in data.items():
        if isinstance(df, pd.DataFrame) and len(df) > 0:
            filename = f"data/raw/{name}_{min(test_years)}_{max(test_years)}.csv"
            df.to_csv(filename, index=False)
            logger.info(f"Saved: {filename}")
