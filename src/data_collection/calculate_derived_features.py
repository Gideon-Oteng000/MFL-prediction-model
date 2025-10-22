"""
Calculate derived features from existing game and team stats data.
This includes home/away splits, turnover differential, streaks, etc.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats
from loguru import logger
from datetime import timedelta


def calculate_home_away_splits(db: Session):
    """Calculate home/away win-loss records and scoring splits from game data."""
    logger.info("Calculating home/away splits...")

    # Get all teams
    teams = db.query(Team).all()

    updates_count = 0

    for team in teams:
        # Get all finished games for this team, ordered by date
        home_games = db.query(Game).filter(
            and_(
                Game.home_team_id == team.id,
                Game.is_finished == True,
                Game.game_type == 'REG'
            )
        ).order_by(Game.game_date).all()

        away_games = db.query(Game).filter(
            and_(
                Game.away_team_id == team.id,
                Game.is_finished == True,
                Game.game_type == 'REG'
            )
        ).order_by(Game.game_date).all()

        # Calculate cumulative stats for each week
        for season in range(2018, 2026):  # Adjust range as needed
            for week in range(1, 23):  # Weeks 1-22 (including playoffs)
                # Get team stats for this week
                team_stats = db.query(TeamStats).filter(
                    and_(
                        TeamStats.team_id == team.id,
                        TeamStats.season == season,
                        TeamStats.week == week
                    )
                ).first()

                if not team_stats:
                    continue

                # Calculate home record up to this week
                home_wins = 0
                home_losses = 0
                points_scored_home = []
                points_allowed_home = []

                for game in home_games:
                    if game.season < season or (game.season == season and game.week < week):
                        if game.home_score is not None and game.away_score is not None:
                            points_scored_home.append(game.home_score)
                            points_allowed_home.append(game.away_score)
                            if game.home_score > game.away_score:
                                home_wins += 1
                            elif game.home_score < game.away_score:
                                home_losses += 1

                # Calculate away record up to this week
                away_wins = 0
                away_losses = 0
                points_scored_away = []
                points_allowed_away = []

                for game in away_games:
                    if game.season < season or (game.season == season and game.week < week):
                        if game.home_score is not None and game.away_score is not None:
                            points_scored_away.append(game.away_score)
                            points_allowed_away.append(game.home_score)
                            if game.away_score > game.home_score:
                                away_wins += 1
                            elif game.away_score < game.home_score:
                                away_losses += 1

                # Update team stats
                team_stats.home_wins = home_wins
                team_stats.home_losses = home_losses
                team_stats.away_wins = away_wins
                team_stats.away_losses = away_losses

                if points_scored_home:
                    team_stats.points_scored_home = sum(points_scored_home) / len(points_scored_home)
                    team_stats.points_allowed_home = sum(points_allowed_home) / len(points_allowed_home)

                if points_scored_away:
                    team_stats.points_scored_away = sum(points_scored_away) / len(points_scored_away)
                    team_stats.points_allowed_away = sum(points_allowed_away) / len(points_allowed_away)

                updates_count += 1

                if updates_count % 100 == 0:
                    db.commit()
                    logger.info(f"Progress: {updates_count} records updated")

    db.commit()
    logger.success(f"Home/away splits calculated for {updates_count} records")
    return updates_count


def calculate_turnover_differential(db: Session):
    """Calculate turnover differential for all team stats."""
    logger.info("Calculating turnover differential...")

    stats = db.query(TeamStats).all()
    updates_count = 0

    for stat in stats:
        if stat.turnovers is not None and stat.interceptions is not None:
            # Turnovers = turnovers committed (bad)
            # Interceptions = turnovers forced on defense (good)
            # Note: This is simplified - ideally we'd have fumbles forced too
            stat.turnover_differential = (stat.interceptions or 0) - (stat.turnovers or 0)
            stat.turnovers_forced = stat.interceptions  # Store interceptions as turnovers forced
            updates_count += 1

            if updates_count % 100 == 0:
                db.commit()
                logger.info(f"Progress: {updates_count} records updated")

    db.commit()
    logger.success(f"Turnover differential calculated for {updates_count} records")
    return updates_count


def calculate_days_rest(db: Session):
    """
    Calculate days of rest before each game.
    This will be stored as a feature during feature engineering.
    Returns a dictionary mapping game_id to days_rest for each team.
    """
    logger.info("Calculating days of rest for games...")

    games = db.query(Game).filter(
        and_(
            Game.game_type == 'REG',
            Game.is_finished == True
        )
    ).order_by(Game.season, Game.week).all()

    # Track last game date for each team
    team_last_game = {}
    days_rest_data = {}

    for game in games:
        home_rest = 7  # Default to 7 days (typical week)
        away_rest = 7

        # Check if we have previous game for home team
        if game.home_team_id in team_last_game:
            last_date = team_last_game[game.home_team_id]
            home_rest = (game.game_date - last_date).days

        # Check if we have previous game for away team
        if game.away_team_id in team_last_game:
            last_date = team_last_game[game.away_team_id]
            away_rest = (game.game_date - last_date).days

        # Update last game date for both teams
        team_last_game[game.home_team_id] = game.game_date
        team_last_game[game.away_team_id] = game.game_date

        # Store days rest data
        days_rest_data[game.game_id] = {
            'home_days_rest': home_rest,
            'away_days_rest': away_rest
        }

    logger.success(f"Days of rest calculated for {len(days_rest_data)} games")
    return days_rest_data


def calculate_recent_performance(db: Session, lookback_games=3):
    """
    Calculate win percentage and scoring average over last N games.
    This will be added to AdvancedTeamStats or used in feature engineering.
    """
    logger.info(f"Calculating recent performance (last {lookback_games} games)...")

    teams = db.query(Team).all()
    performance_data = {}

    for team in teams:
        # Get all games for this team
        games = db.query(Game).filter(
            and_(
                ((Game.home_team_id == team.id) | (Game.away_team_id == team.id)),
                Game.is_finished == True,
                Game.game_type == 'REG'
            )
        ).order_by(Game.game_date).all()

        # Calculate rolling performance
        for i, game in enumerate(games):
            # Look at previous N games
            start_idx = max(0, i - lookback_games)
            recent_games = games[start_idx:i]

            if len(recent_games) == 0:
                continue

            wins = 0
            points_scored = []
            points_allowed = []

            for g in recent_games:
                if g.home_team_id == team.id:
                    points_scored.append(g.home_score)
                    points_allowed.append(g.away_score)
                    if g.home_score > g.away_score:
                        wins += 1
                else:
                    points_scored.append(g.away_score)
                    points_allowed.append(g.home_score)
                    if g.away_score > g.home_score:
                        wins += 1

            key = (team.id, game.season, game.week)
            performance_data[key] = {
                'recent_win_pct': wins / len(recent_games) if recent_games else 0,
                'recent_ppg': sum(points_scored) / len(points_scored) if points_scored else 0,
                'recent_pa': sum(points_allowed) / len(points_allowed) if points_allowed else 0,
            }

    logger.success(f"Recent performance calculated for {len(performance_data)} team-week combinations")
    return performance_data


def main():
    """Run all derived feature calculations."""
    logger.info("=" * 60)
    logger.info("CALCULATING DERIVED FEATURES")
    logger.info("=" * 60)

    db = SessionLocal()

    try:
        # Calculate home/away splits
        calculate_home_away_splits(db)

        # Calculate turnover differential
        calculate_turnover_differential(db)

        # Calculate days of rest (returns dict for feature engineering)
        days_rest_data = calculate_days_rest(db)
        logger.info(f"Days rest data available for {len(days_rest_data)} games")

        # Calculate recent performance (returns dict for feature engineering)
        performance_data = calculate_recent_performance(db)
        logger.info(f"Performance data available for {len(performance_data)} team-weeks")

        logger.success("All derived features calculated successfully!")

    except Exception as e:
        logger.error(f"Error calculating derived features: {e}")
        db.rollback()
        raise
    finally:
        db.close()

    logger.info("=" * 60)
    logger.info("CALCULATION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
