"""
Calculate advanced statistics and rolling averages for teams.
"""
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Team, TeamStats
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger


def calculate_rolling_averages(db: Session):
    """Calculate rolling averages for all teams."""
    logger.info("Calculating rolling averages...")

    teams = db.query(Team).all()
    total_created = 0
    total_updated = 0

    for team in teams:
        logger.info(f"Processing team: {team.team_abbr}")

        # Get all stats ordered by season and week
        all_stats = db.query(TeamStats).filter(
            TeamStats.team_id == team.id
        ).order_by(TeamStats.season, TeamStats.week).all()

        if not all_stats:
            continue

        for idx, stats in enumerate(all_stats):
            # Get previous games for rolling averages
            previous_3_games = all_stats[max(0, idx - 3):idx]
            previous_5_games = all_stats[max(0, idx - 5):idx]

            # Get all games in current season up to this week
            season_games = [s for s in all_stats if s.season == stats.season and s.week <= stats.week]

            # Check if advanced stats already exist
            adv_stats = db.query(AdvancedTeamStats).filter(
                and_(
                    AdvancedTeamStats.team_id == team.id,
                    AdvancedTeamStats.season == stats.season,
                    AdvancedTeamStats.week == stats.week
                )
            ).first()

            if not adv_stats:
                adv_stats = AdvancedTeamStats(
                    team_id=team.id,
                    season=stats.season,
                    week=stats.week
                )
                db.add(adv_stats)
                total_created += 1
            else:
                total_updated += 1

            # Calculate 3-game rolling averages
            if len(previous_3_games) > 0:
                points_scored = [s.points_scored for s in previous_3_games if s.points_scored is not None]
                points_allowed = [s.points_allowed for s in previous_3_games if s.points_allowed is not None]
                total_yards = [s.total_yards for s in previous_3_games if s.total_yards is not None]

                adv_stats.rolling_avg_points_scored = float(np.mean(points_scored)) if points_scored else None
                adv_stats.rolling_avg_points_allowed = float(np.mean(points_allowed)) if points_allowed else None
                adv_stats.rolling_avg_total_yards = float(np.mean(total_yards)) if total_yards else None

            # Calculate 5-game rolling averages
            if len(previous_5_games) > 0:
                points_scored_5 = [s.points_scored for s in previous_5_games if s.points_scored is not None]
                points_allowed_5 = [s.points_allowed for s in previous_5_games if s.points_allowed is not None]

                adv_stats.rolling_5game_points_scored = float(np.mean(points_scored_5)) if points_scored_5 else None
                adv_stats.rolling_5game_points_allowed = float(np.mean(points_allowed_5)) if points_allowed_5 else None

            # Calculate season averages
            if season_games:
                season_points_scored = [s.points_scored for s in season_games if s.points_scored is not None]
                season_points_allowed = [s.points_allowed for s in season_games if s.points_allowed is not None]
                season_yards = [s.total_yards for s in season_games if s.total_yards is not None]

                adv_stats.season_avg_points_scored = float(np.mean(season_points_scored)) if season_points_scored else None
                adv_stats.season_avg_points_allowed = float(np.mean(season_points_allowed)) if season_points_allowed else None
                adv_stats.season_avg_total_yards = float(np.mean(season_yards)) if season_yards else None

            # Calculate basic efficiency metrics
            if stats.total_yards and stats.total_yards > 0:
                adv_stats.yards_per_play = stats.total_yards / 65  # Approximate plays per game

            if stats.passing_yards and stats.total_yards:
                adv_stats.yards_per_pass_attempt = stats.passing_yards / 30  # Approximate pass attempts

            if stats.rushing_yards and stats.total_yards:
                adv_stats.yards_per_rush_attempt = stats.rushing_yards / 25  # Approximate rush attempts

            # Calculate trends (simple linear regression on last 5 games)
            if len(previous_5_games) >= 3:
                points_trend_data = [s.points_scored for s in previous_5_games if s.points_scored is not None]
                if len(points_trend_data) >= 3:
                    x = np.arange(len(points_trend_data))
                    slope = float(np.polyfit(x, points_trend_data, 1)[0])
                    adv_stats.points_trend = slope

                    # Classify trend
                    if slope > 2:
                        adv_stats.performance_trend = "improving"
                    elif slope < -2:
                        adv_stats.performance_trend = "declining"
                    else:
                        adv_stats.performance_trend = "stable"

            # Defensive metrics
            if stats.sacks is not None:
                adv_stats.sacks_per_game = float(stats.sacks)

            if stats.interceptions is not None:
                adv_stats.interceptions_per_game = float(stats.interceptions)

        # Commit after each team
        if (total_created + total_updated) % 100 == 0:
            db.commit()
            logger.info(f"Progress: {total_created} created, {total_updated} updated")

    db.commit()
    logger.success(f"Rolling averages complete: {total_created} created, {total_updated} updated")
    return total_created, total_updated


def main():
    """Main function to calculate advanced statistics."""
    db = SessionLocal()
    try:
        logger.info("=" * 60)
        logger.info("Calculating Advanced Statistics")
        logger.info("=" * 60)

        created, updated = calculate_rolling_averages(db)

        logger.info("\n" + "=" * 60)
        logger.info("Advanced Statistics Complete!")
        logger.info("=" * 60)
        logger.info(f"Created: {created}")
        logger.info(f"Updated: {updated}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error calculating advanced stats: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
