"""
Enhance team statistics by calculating additional metrics from game results.
"""
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats
from loguru import logger


def calculate_points_from_games(db: Session):
    """Calculate points scored and allowed from game results."""
    logger.info("Calculating points scored/allowed from game results...")

    # Get all teams
    teams = db.query(Team).all()
    updated_count = 0

    for team in teams:
        logger.info(f"Processing team: {team.team_abbr}")

        # Get all finished games for this team
        home_games = db.query(Game).filter(
            and_(
                Game.home_team_id == team.id,
                Game.is_finished == True,
                Game.home_score.isnot(None)
            )
        ).all()

        away_games = db.query(Game).filter(
            and_(
                Game.away_team_id == team.id,
                Game.is_finished == True,
                Game.away_score.isnot(None)
            )
        ).all()

        # Process home games
        for game in home_games:
            # Find or create team stats for this season/week
            stats = db.query(TeamStats).filter(
                and_(
                    TeamStats.team_id == team.id,
                    TeamStats.season == game.season,
                    TeamStats.week == game.week
                )
            ).first()

            if not stats:
                stats = TeamStats(
                    team_id=team.id,
                    season=game.season,
                    week=game.week
                )
                db.add(stats)

            # Update points
            stats.points_scored = game.home_score
            stats.points_allowed = game.away_score

            # Update win/loss (we'll recalculate cumulative later)
            updated_count += 1

        # Process away games
        for game in away_games:
            stats = db.query(TeamStats).filter(
                and_(
                    TeamStats.team_id == team.id,
                    TeamStats.season == game.season,
                    TeamStats.week == game.week
                )
            ).first()

            if not stats:
                stats = TeamStats(
                    team_id=team.id,
                    season=game.season,
                    week=game.week
                )
                db.add(stats)

            stats.points_scored = game.away_score
            stats.points_allowed = game.home_score
            updated_count += 1

        # Commit after each team
        if updated_count % 100 == 0:
            db.commit()
            logger.info(f"Progress: {updated_count} stats updated")

    db.commit()
    logger.success(f"Points calculation complete: {updated_count} stats updated")
    return updated_count


def calculate_win_loss_records(db: Session):
    """Calculate cumulative win/loss records for each team by season."""
    logger.info("Calculating win/loss records...")

    teams = db.query(Team).all()
    updated_count = 0

    for team in teams:
        # Get unique seasons
        seasons = db.query(TeamStats.season).filter(
            TeamStats.team_id == team.id
        ).distinct().all()

        for (season,) in seasons:
            # Get all weeks for this season, ordered
            weekly_stats = db.query(TeamStats).filter(
                and_(
                    TeamStats.team_id == team.id,
                    TeamStats.season == season
                )
            ).order_by(TeamStats.week).all()

            cumulative_wins = 0
            cumulative_losses = 0
            cumulative_ties = 0

            for stats in weekly_stats:
                # Determine if won, lost, or tied
                if stats.points_scored is not None and stats.points_allowed is not None:
                    if stats.points_scored > stats.points_allowed:
                        cumulative_wins += 1
                    elif stats.points_scored < stats.points_allowed:
                        cumulative_losses += 1
                    else:
                        cumulative_ties += 1

                # Update cumulative record
                stats.wins = cumulative_wins
                stats.losses = cumulative_losses
                stats.ties = cumulative_ties
                updated_count += 1

            db.commit()

    logger.success(f"Win/loss records updated: {updated_count} records")
    return updated_count


def main():
    """Main function to enhance statistics."""
    db = SessionLocal()
    try:
        logger.info("=" * 60)
        logger.info("Enhancing Team Statistics")
        logger.info("=" * 60)

        # Step 1: Calculate points from games
        logger.info("\n[STEP 1/2] Calculating points from game results...")
        points_updated = calculate_points_from_games(db)

        # Step 2: Calculate win/loss records
        logger.info("\n[STEP 2/2] Calculating win/loss records...")
        records_updated = calculate_win_loss_records(db)

        logger.info("\n" + "=" * 60)
        logger.info("Enhancement Complete!")
        logger.info("=" * 60)
        logger.info(f"Points updated: {points_updated}")
        logger.info(f"Records updated: {records_updated}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error enhancing stats: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
