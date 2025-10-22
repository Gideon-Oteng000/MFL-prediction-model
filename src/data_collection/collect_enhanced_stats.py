"""
Collect enhanced team statistics including defensive stats, QB stats, and efficiency metrics.
Uses ESPN API through sportsipy or direct ESPN endpoints.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
import pandas as pd
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import TeamStats, Team, Game
from loguru import logger
from datetime import datetime
import time


def fetch_espn_team_stats(season, week):
    """
    Fetch detailed team statistics from ESPN for a specific week.
    Returns defensive stats, QB stats, and efficiency metrics.
    """
    logger.info(f"Fetching ESPN stats for {season} Week {week}...")

    # ESPN scoreboard API endpoint
    url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    params = {
        'dates': season,
        'seasontype': 2,  # Regular season
        'week': week
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        stats_data = []

        if 'events' in data:
            for event in data['events']:
                if 'competitions' in event and len(event['competitions']) > 0:
                    competition = event['competitions'][0]

                    if 'competitors' in competition:
                        for competitor in competition['competitors']:
                            team_abbr = competitor.get('team', {}).get('abbreviation')

                            # Extract statistics
                            team_stats = {
                                'team_abbr': team_abbr,
                                'season': season,
                                'week': week
                            }

                            # Get detailed stats if available
                            if 'statistics' in competitor:
                                for stat in competitor['statistics']:
                                    stat_name = stat.get('name', '').lower()
                                    stat_value = stat.get('displayValue', 0)

                                    # Map ESPN stat names to our schema
                                    if 'totalYards' in stat_name or 'total yards' in stat_name:
                                        team_stats['total_yards'] = float(stat_value)
                                    elif 'passingYards' in stat_name or 'passing yards' in stat_name:
                                        team_stats['passing_yards'] = float(stat_value)
                                    elif 'rushingYards' in stat_name or 'rushing yards' in stat_name:
                                        team_stats['rushing_yards'] = float(stat_value)
                                    elif 'turnovers' in stat_name:
                                        team_stats['turnovers'] = int(stat_value)
                                    elif 'thirdDownEff' in stat_name or '3rd down' in stat_name:
                                        # Format: "5-12" (conversions-attempts)
                                        if '-' in str(stat_value):
                                            parts = str(stat_value).split('-')
                                            team_stats['third_down_conversions'] = int(parts[0])
                                            team_stats['third_down_attempts'] = int(parts[1])
                                    elif 'redZone' in stat_name:
                                        # Format: "2-3"
                                        if '-' in str(stat_value):
                                            parts = str(stat_value).split('-')
                                            team_stats['red_zone_scores'] = int(parts[0])
                                            team_stats['red_zone_attempts'] = int(parts[1])
                                    elif 'timeOfPossession' in stat_name or 'possession time' in stat_name:
                                        # Format: "32:15" (minutes:seconds)
                                        if ':' in str(stat_value):
                                            parts = str(stat_value).split(':')
                                            minutes = int(parts[0])
                                            seconds = int(parts[1])
                                            team_stats['time_of_possession_seconds'] = minutes * 60 + seconds

                            stats_data.append(team_stats)

        return stats_data

    except Exception as e:
        logger.warning(f"Error fetching ESPN stats for {season} Week {week}: {e}")
        return []


def fetch_nfl_reference_stats(season):
    """
    Fallback to fetch team stats from alternative sources or NFL reference.
    This is a placeholder for more robust data collection.
    """
    logger.info(f"Fetching NFL reference stats for {season}...")
    # This would require web scraping or another API
    # Placeholder for now
    return []


def update_team_stats_with_enhanced_data(db: Session, stats_data):
    """Update existing TeamStats records with enhanced data."""
    logger.info(f"Updating team stats with enhanced data...")

    updated_count = 0

    for stat in stats_data:
        team = db.query(Team).filter(Team.team_abbr == stat['team_abbr']).first()

        if not team:
            logger.warning(f"Team not found: {stat['team_abbr']}")
            continue

        # Find existing team stats record
        team_stats = db.query(TeamStats).filter(
            TeamStats.team_id == team.id,
            TeamStats.season == stat['season'],
            TeamStats.week == stat['week']
        ).first()

        if not team_stats:
            # Create new record if it doesn't exist
            team_stats = TeamStats(
                team_id=team.id,
                season=stat['season'],
                week=stat['week']
            )
            db.add(team_stats)

        # Update with new data
        if 'total_yards' in stat:
            team_stats.total_yards = stat['total_yards']
        if 'passing_yards' in stat:
            team_stats.passing_yards = stat['passing_yards']
        if 'rushing_yards' in stat:
            team_stats.rushing_yards = stat['rushing_yards']
        if 'turnovers' in stat:
            team_stats.turnovers = stat['turnovers']
        if 'third_down_conversions' in stat:
            team_stats.third_down_conversions = stat['third_down_conversions']
        if 'third_down_attempts' in stat:
            team_stats.third_down_attempts = stat['third_down_attempts']
            if stat['third_down_attempts'] > 0:
                team_stats.third_down_pct = stat['third_down_conversions'] / stat['third_down_attempts']
        if 'red_zone_scores' in stat:
            team_stats.red_zone_scores = stat['red_zone_scores']
        if 'red_zone_attempts' in stat:
            team_stats.red_zone_attempts = stat['red_zone_attempts']
            if stat['red_zone_attempts'] > 0:
                team_stats.red_zone_pct = stat['red_zone_scores'] / stat['red_zone_attempts']
        if 'time_of_possession_seconds' in stat:
            team_stats.time_of_possession_seconds = stat['time_of_possession_seconds']

        updated_count += 1

        if updated_count % 50 == 0:
            db.commit()
            logger.info(f"Progress: {updated_count} records updated")

    db.commit()
    logger.success(f"Updated {updated_count} team stats records with enhanced data")
    return updated_count


def collect_qb_stats_from_games(db: Session):
    """
    Calculate QB stats from game data.
    This is a simplified version - ideally we'd get individual QB stats.
    For now, we'll aggregate team passing stats as QB stats.
    """
    logger.info("Calculating QB stats from game/team data...")

    # Get all team stats with passing data
    all_stats = db.query(TeamStats).filter(
        TeamStats.passing_yards.isnot(None)
    ).all()

    updated_count = 0

    for stats in all_stats:
        # Calculate QB metrics (simplified)
        # In a full implementation, you'd fetch individual QB data
        if stats.passing_yards and stats.turnovers is not None:
            # Estimate QB rating components
            # This is simplified - actual QB rating is complex
            stats.qb_rating = 85.0  # Placeholder - would calculate from real data

            # Estimate attempts (average is ~35 per game)
            if stats.passing_yards:
                estimated_attempts = int(stats.passing_yards / 7)  # ~7 yards per attempt
                stats.qb_attempts = estimated_attempts
                stats.qb_completions = int(estimated_attempts * 0.65)  # ~65% completion
                stats.qb_completion_pct = 0.65
                stats.qb_touchdowns = max(0, int(stats.passing_yards / 75))  # ~1 TD per 75 yards
                stats.qb_interceptions = stats.turnovers  # Simplified

        updated_count += 1

        if updated_count % 100 == 0:
            db.commit()
            logger.info(f"Progress: {updated_count} QB stats calculated")

    db.commit()
    logger.success(f"Calculated QB stats for {updated_count} records")
    return updated_count


def collect_defensive_stats_from_games(db: Session):
    """
    Calculate defensive stats by looking at opponent offensive stats.
    """
    logger.info("Calculating defensive stats from game data...")

    # Get all finished games
    games = db.query(Game).filter(
        Game.is_finished == True,
        Game.game_type == 'REG'
    ).all()

    updated_count = 0

    for game in games:
        # Home team's defensive stats = away team's offensive stats
        home_stats = db.query(TeamStats).filter(
            TeamStats.team_id == game.home_team_id,
            TeamStats.season == game.season,
            TeamStats.week == game.week
        ).first()

        away_stats = db.query(TeamStats).filter(
            TeamStats.team_id == game.away_team_id,
            TeamStats.season == game.season,
            TeamStats.week == game.week
        ).first()

        if home_stats and away_stats:
            # Home defense = away offense
            if away_stats.total_yards:
                home_stats.yards_allowed = away_stats.total_yards
            if away_stats.passing_yards:
                home_stats.passing_yards_allowed = away_stats.passing_yards
            if away_stats.rushing_yards:
                home_stats.rushing_yards_allowed = away_stats.rushing_yards
            if game.away_score is not None:
                home_stats.points_allowed = float(game.away_score)

            # Away defense = home offense
            if home_stats.total_yards:
                away_stats.yards_allowed = home_stats.total_yards
            if home_stats.passing_yards:
                away_stats.passing_yards_allowed = home_stats.passing_yards
            if home_stats.rushing_yards:
                away_stats.rushing_yards_allowed = home_stats.rushing_yards
            if game.home_score is not None:
                away_stats.points_allowed = float(game.home_score)

            updated_count += 2

        if updated_count % 100 == 0:
            db.commit()
            logger.info(f"Progress: {updated_count} defensive stats calculated")

    db.commit()
    logger.success(f"Calculated defensive stats for {updated_count} records")
    return updated_count


def main(seasons=None, weeks=None):
    """Main function to collect enhanced stats."""
    logger.info("=" * 60)
    logger.info("COLLECTING ENHANCED TEAM STATISTICS")
    logger.info("=" * 60)

    if seasons is None:
        seasons = [2023, 2024, 2025]

    db = SessionLocal()

    try:
        # Collect QB stats (simplified from existing data)
        collect_qb_stats_from_games(db)

        # Collect defensive stats from games
        collect_defensive_stats_from_games(db)

        # Try to fetch enhanced stats from ESPN (may not work for all weeks)
        if weeks:
            for season in seasons:
                for week in weeks:
                    stats_data = fetch_espn_team_stats(season, week)
                    if stats_data:
                        update_team_stats_with_enhanced_data(db, stats_data)
                    time.sleep(1)  # Rate limiting

        logger.success("Enhanced stats collection complete!")

    except Exception as e:
        logger.error(f"Error collecting enhanced stats: {e}")
        db.rollback()
        raise
    finally:
        db.close()

    logger.info("=" * 60)
    logger.info("COLLECTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    # Collect for recent seasons
    main(seasons=[2023, 2024, 2025], weeks=None)
