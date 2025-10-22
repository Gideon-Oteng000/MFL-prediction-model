"""
Advanced statistics and rolling averages for NFL teams.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.orm import relationship
from src.database.connection import Base


class AdvancedTeamStats(Base):
    """Advanced team statistics and calculated metrics."""
    __tablename__ = "advanced_team_stats"
    __table_args__ = (
        UniqueConstraint('team_id', 'season', 'week', name='_team_season_week_uc'),
    )

    id = Column(Integer, primary_key=True, index=True)
    team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)

    # Efficiency Metrics
    offensive_efficiency = Column(Float)  # Points per play
    defensive_efficiency = Column(Float)  # Points allowed per play
    third_down_conversion_rate = Column(Float)
    red_zone_efficiency = Column(Float)
    turnover_differential = Column(Integer)

    # Pace and Volume
    plays_per_game = Column(Float)
    time_of_possession = Column(Float)  # Minutes

    # Advanced Offensive Metrics
    yards_per_play = Column(Float)
    yards_per_pass_attempt = Column(Float)
    yards_per_rush_attempt = Column(Float)
    completion_percentage = Column(Float)
    passing_touchdowns = Column(Integer)
    rushing_touchdowns = Column(Integer)

    # Advanced Defensive Metrics
    defensive_yards_per_play = Column(Float)
    defensive_yards_per_pass = Column(Float)
    defensive_yards_per_rush = Column(Float)
    sacks_per_game = Column(Float)
    interceptions_per_game = Column(Float)
    forced_fumbles = Column(Integer)

    # Special Teams
    field_goal_percentage = Column(Float)
    punt_return_yards = Column(Float)
    kick_return_yards = Column(Float)

    # Rolling Averages (last 3 games)
    rolling_avg_points_scored = Column(Float)
    rolling_avg_points_allowed = Column(Float)
    rolling_avg_total_yards = Column(Float)
    rolling_avg_yards_allowed = Column(Float)

    # Rolling Averages (last 5 games)
    rolling_5game_points_scored = Column(Float)
    rolling_5game_points_allowed = Column(Float)

    # Season Averages
    season_avg_points_scored = Column(Float)
    season_avg_points_allowed = Column(Float)
    season_avg_total_yards = Column(Float)

    # Trends
    points_trend = Column(Float)  # Linear regression slope
    performance_trend = Column(String(20))  # "improving", "declining", "stable"

    # Home/Away Splits
    home_win_percentage = Column(Float)
    away_win_percentage = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    team = relationship("Team")
