"""
Collect and process NFL injury data with impact scoring.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import nfl_data_py as nfl
import pandas as pd
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Team, PlayerInjury, TeamInjuryReport
from loguru import logger


# Position importance weights (0-1 scale)
POSITION_WEIGHTS = {
    'QB': 1.0,      # Quarterback - most important
    'LT': 0.7,      # Left Tackle
    'RT': 0.6,      # Right Tackle
    'C': 0.6,       # Center
    'G': 0.5,       # Guard
    'T': 0.6,       # Tackle (generic)
    'WR': 0.7,      # Wide Receiver
    'TE': 0.6,      # Tight End
    'RB': 0.6,      # Running Back
    'FB': 0.4,      # Fullback
    'DE': 0.7,      # Defensive End
    'DT': 0.6,      # Defensive Tackle
    'NT': 0.6,      # Nose Tackle
    'LB': 0.6,      # Linebacker
    'ILB': 0.6,     # Inside Linebacker
    'OLB': 0.6,     # Outside Linebacker
    'CB': 0.7,      # Cornerback
    'S': 0.6,       # Safety
    'FS': 0.6,      # Free Safety
    'SS': 0.6,      # Strong Safety
    'DB': 0.6,      # Defensive Back (generic)
    'K': 0.3,       # Kicker
    'P': 0.2,       # Punter
    'LS': 0.1,      # Long Snapper
}

# Injury severity weights (0-1 scale)
INJURY_SEVERITY = {
    'Out': 1.0,
    'Doubtful': 0.7,
    'Questionable': 0.3,
    'IR': 1.0,  # Injured Reserve
}


def calculate_impact_score(position, report_status):
    """Calculate injury impact score based on position and status."""
    position_importance = POSITION_WEIGHTS.get(position, 0.4)  # Default 0.4 for unknown
    injury_severity = INJURY_SEVERITY.get(report_status, 0.5)  # Default 0.5 for unknown

    # Combined score (0-1 scale)
    impact = position_importance * injury_severity

    return position_importance, injury_severity, impact


def collect_injury_data(seasons):
    """Collect injury data from NFL."""
    logger.info(f"Fetching injury data for seasons: {seasons}")

    try:
        injuries_df = nfl.import_injuries(seasons)
        logger.success(f"Collected {len(injuries_df)} injury records")
        return injuries_df
    except Exception as e:
        logger.error(f"Error fetching injuries: {e}")
        return pd.DataFrame()


def process_and_store_injuries(db: Session, injuries_df: pd.DataFrame):
    """Process injury data and store in database with impact scores."""
    logger.info("Processing and storing injury data...")

    if injuries_df.empty:
        logger.warning("No injury data to process")
        return 0, 0

    stored_count = 0
    updated_count = 0

    for _, inj in injuries_df.iterrows():
        # Get team from database
        team = db.query(Team).filter(Team.team_abbr == inj['team']).first()

        if not team:
            logger.warning(f"Team not found: {inj['team']}")
            continue

        # Calculate impact score
        position_importance, injury_severity, impact_score = calculate_impact_score(
            inj['position'],
            inj['report_status']
        )

        # Check if injury record already exists
        existing = db.query(PlayerInjury).filter(
            and_(
                PlayerInjury.team_id == team.id,
                PlayerInjury.season == inj['season'],
                PlayerInjury.week == inj['week'],
                PlayerInjury.gsis_id == inj['gsis_id']
            )
        ).first()

        if existing:
            # Update existing record
            existing.primary_injury = inj['report_primary_injury']
            existing.secondary_injury = inj['report_secondary_injury']
            existing.report_status = inj['report_status']
            existing.practice_status = inj['practice_status']
            existing.position_importance = position_importance
            existing.injury_severity = injury_severity
            existing.impact_score = impact_score
            existing.date_modified = pd.to_datetime(inj['date_modified']) if pd.notna(inj['date_modified']) else None
            updated_count += 1
        else:
            # Create new record
            player_injury = PlayerInjury(
                team_id=team.id,
                season=int(inj['season']),
                week=int(inj['week']),
                gsis_id=inj['gsis_id'],
                player_name=inj['full_name'],
                position=inj['position'],
                primary_injury=inj['report_primary_injury'],
                secondary_injury=inj['report_secondary_injury'],
                report_status=inj['report_status'],
                practice_status=inj['practice_status'],
                position_importance=position_importance,
                injury_severity=injury_severity,
                impact_score=impact_score,
                date_modified=pd.to_datetime(inj['date_modified']) if pd.notna(inj['date_modified']) else None
            )
            db.add(player_injury)
            stored_count += 1

        if (stored_count + updated_count) % 100 == 0:
            db.commit()
            logger.info(f"Progress: {stored_count} new, {updated_count} updated")

    db.commit()
    logger.success(f"Stored {stored_count} new injuries, updated {updated_count}")

    return stored_count, updated_count


def calculate_team_injury_reports(db: Session, season, week=None):
    """Calculate aggregate team injury reports."""
    logger.info(f"Calculating team injury reports for {season}...")

    # Get all teams
    teams = db.query(Team).all()

    report_count = 0

    for team in teams:
        # Determine weeks to process
        if week:
            weeks = [week]
        else:
            # Get all weeks with injury data for this team/season
            weeks_query = db.query(PlayerInjury.week).filter(
                and_(
                    PlayerInjury.team_id == team.id,
                    PlayerInjury.season == season
                )
            ).distinct()
            weeks = [w[0] for w in weeks_query.all()]

        for wk in weeks:
            # Get all injuries for this team/season/week
            injuries = db.query(PlayerInjury).filter(
                and_(
                    PlayerInjury.team_id == team.id,
                    PlayerInjury.season == season,
                    PlayerInjury.week == wk
                )
            ).all()

            if not injuries:
                continue

            # Calculate aggregates
            total_injuries = len(injuries)
            key_injuries_out = sum(1 for i in injuries if i.report_status == 'Out')
            key_injuries_questionable = sum(1 for i in injuries if i.report_status == 'Questionable')

            # Position-specific counts (Out status only)
            qb_out = sum(1 for i in injuries if i.position == 'QB' and i.report_status == 'Out')
            rb_out = sum(1 for i in injuries if i.position == 'RB' and i.report_status == 'Out')
            wr_out = sum(1 for i in injuries if i.position == 'WR' and i.report_status == 'Out')
            te_out = sum(1 for i in injuries if i.position == 'TE' and i.report_status == 'Out')

            # Offensive line
            ol_out = sum(1 for i in injuries if i.position in ['LT', 'RT', 'C', 'G', 'T'] and i.report_status == 'Out')

            # Defensive line
            dl_out = sum(1 for i in injuries if i.position in ['DE', 'DT', 'NT'] and i.report_status == 'Out')

            # Linebackers
            lb_out = sum(1 for i in injuries if i.position in ['LB', 'ILB', 'OLB'] and i.report_status == 'Out')

            # Defensive backs
            db_out = sum(1 for i in injuries if i.position in ['CB', 'S', 'FS', 'SS', 'DB'] and i.report_status == 'Out')

            # Calculate impact scores
            total_impact_score = sum(i.impact_score for i in injuries if i.impact_score)

            # Separate offensive and defensive impact
            offensive_positions = {'QB', 'RB', 'WR', 'TE', 'LT', 'RT', 'C', 'G', 'T', 'FB'}
            defensive_positions = {'DE', 'DT', 'NT', 'LB', 'ILB', 'OLB', 'CB', 'S', 'FS', 'SS', 'DB'}

            offensive_impact = sum(i.impact_score for i in injuries if i.position in offensive_positions and i.impact_score)
            defensive_impact = sum(i.impact_score for i in injuries if i.position in defensive_positions and i.impact_score)

            # Check if report exists
            existing_report = db.query(TeamInjuryReport).filter(
                and_(
                    TeamInjuryReport.team_id == team.id,
                    TeamInjuryReport.season == season,
                    TeamInjuryReport.week == wk
                )
            ).first()

            if existing_report:
                # Update existing
                existing_report.total_injuries = total_injuries
                existing_report.key_injuries_out = key_injuries_out
                existing_report.key_injuries_questionable = key_injuries_questionable
                existing_report.qb_out = qb_out
                existing_report.rb_out = rb_out
                existing_report.wr_out = wr_out
                existing_report.te_out = te_out
                existing_report.ol_out = ol_out
                existing_report.dl_out = dl_out
                existing_report.lb_out = lb_out
                existing_report.db_out = db_out
                existing_report.total_impact_score = total_impact_score
                existing_report.offensive_impact = offensive_impact
                existing_report.defensive_impact = defensive_impact
            else:
                # Create new
                injury_report = TeamInjuryReport(
                    team_id=team.id,
                    season=season,
                    week=wk,
                    total_injuries=total_injuries,
                    key_injuries_out=key_injuries_out,
                    key_injuries_questionable=key_injuries_questionable,
                    qb_out=qb_out,
                    rb_out=rb_out,
                    wr_out=wr_out,
                    te_out=te_out,
                    ol_out=ol_out,
                    dl_out=dl_out,
                    lb_out=lb_out,
                    db_out=db_out,
                    total_impact_score=total_impact_score,
                    offensive_impact=offensive_impact,
                    defensive_impact=defensive_impact
                )
                db.add(injury_report)

            report_count += 1

            if report_count % 50 == 0:
                db.commit()
                logger.info(f"Progress: {report_count} injury reports processed")

    db.commit()
    logger.success(f"Created/updated {report_count} team injury reports")

    return report_count


def main(seasons=None):
    """Main injury collection pipeline."""
    if seasons is None:
        current_year = datetime.now().year
        seasons = [current_year]

    logger.info("=" * 60)
    logger.info("NFL INJURY DATA COLLECTION")
    logger.info(f"Seasons: {seasons}")
    logger.info("=" * 60)

    # Collect injury data
    injuries_df = collect_injury_data(seasons)

    if injuries_df.empty:
        logger.error("No injury data collected. Exiting.")
        return

    # Connect to database
    db = SessionLocal()

    try:
        # Store individual injuries
        stored, updated = process_and_store_injuries(db, injuries_df)

        # Calculate team-level injury reports
        for season in seasons:
            calculate_team_injury_reports(db, season)

        logger.success("Injury data collection complete!")

    except Exception as e:
        logger.error(f"Error in injury collection: {e}")
        db.rollback()
        raise
    finally:
        db.close()

    logger.info("=" * 60)


if __name__ == "__main__":
    # Run for current and recent seasons
    current_year = datetime.now().year
    seasons = [current_year - 1, current_year]
    main(seasons=seasons)
