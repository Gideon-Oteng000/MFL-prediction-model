"""
Database models for NFL prediction system.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Date, JSON
from sqlalchemy.orm import relationship
from src.database.connection import Base


class Team(Base):
    """NFL Team information."""
    __tablename__ = "teams"

    id = Column(Integer, primary_key=True, index=True)
    team_abbr = Column(String(5), unique=True, nullable=False, index=True)
    team_name = Column(String(100), nullable=False)
    team_city = Column(String(100))
    conference = Column(String(3))  # AFC or NFC
    division = Column(String(50))   # North, South, East, West
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    home_games = relationship("Game", foreign_keys="Game.home_team_id", back_populates="home_team")
    away_games = relationship("Game", foreign_keys="Game.away_team_id", back_populates="away_team")
    team_stats = relationship("TeamStats", back_populates="team")


class Game(Base):
    """NFL Game information."""
    __tablename__ = "games"

    id = Column(Integer, primary_key=True, index=True)
    game_id = Column(String(50), unique=True, nullable=False, index=True)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)
    game_type = Column(String(10))  # REG, POST, PRE
    game_date = Column(DateTime, nullable=False)

    home_team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    away_team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)

    home_score = Column(Integer)
    away_score = Column(Integer)

    home_spread = Column(Float)
    away_spread = Column(Float)
    total_line = Column(Float)

    is_finished = Column(Boolean, default=False)
    stadium = Column(String(100))
    weather = Column(JSON)  # Store weather conditions as JSON

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    home_team = relationship("Team", foreign_keys=[home_team_id], back_populates="home_games")
    away_team = relationship("Team", foreign_keys=[away_team_id], back_populates="away_games")
    predictions = relationship("Prediction", back_populates="game")


class TeamStats(Base):
    """Team statistics for a specific season/week."""
    __tablename__ = "team_stats"

    id = Column(Integer, primary_key=True, index=True)
    team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)

    # Offensive stats
    points_scored = Column(Float)
    total_yards = Column(Float)
    passing_yards = Column(Float)
    rushing_yards = Column(Float)
    turnovers = Column(Integer)

    # Defensive stats
    points_allowed = Column(Float)
    yards_allowed = Column(Float)
    passing_yards_allowed = Column(Float)
    rushing_yards_allowed = Column(Float)
    sacks = Column(Integer)
    interceptions = Column(Integer)
    turnovers_forced = Column(Integer)

    # Win/Loss record
    wins = Column(Integer, default=0)
    losses = Column(Integer, default=0)
    ties = Column(Integer, default=0)

    # Home/Away split stats
    home_wins = Column(Integer, default=0)
    home_losses = Column(Integer, default=0)
    away_wins = Column(Integer, default=0)
    away_losses = Column(Integer, default=0)
    points_scored_home = Column(Float)
    points_scored_away = Column(Float)
    points_allowed_home = Column(Float)
    points_allowed_away = Column(Float)

    # Advanced efficiency stats
    third_down_conversions = Column(Integer)
    third_down_attempts = Column(Integer)
    third_down_pct = Column(Float)
    third_down_defense_conversions = Column(Integer)
    third_down_defense_attempts = Column(Integer)
    third_down_defense_pct = Column(Float)
    red_zone_attempts = Column(Integer)
    red_zone_scores = Column(Integer)
    red_zone_pct = Column(Float)

    # Turnover differential
    turnover_differential = Column(Integer)

    # Time of possession
    time_of_possession_seconds = Column(Integer)

    # QB stats
    qb_rating = Column(Float)
    qb_completions = Column(Integer)
    qb_attempts = Column(Integer)
    qb_completion_pct = Column(Float)
    qb_touchdowns = Column(Integer)
    qb_interceptions = Column(Integer)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    team = relationship("Team", back_populates="team_stats")


class Prediction(Base):
    """Model predictions for games."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    game_id = Column(Integer, ForeignKey("games.id"), nullable=False)
    model_version = Column(String(50), nullable=False)

    predicted_home_score = Column(Float)
    predicted_away_score = Column(Float)
    predicted_winner = Column(String(5))
    win_probability = Column(Float)

    predicted_spread = Column(Float)
    predicted_total = Column(Float)

    confidence_score = Column(Float)

    features_used = Column(JSON)  # Store feature importance as JSON

    is_correct = Column(Boolean)  # Set after game is finished

    created_at = Column(DateTime, default=datetime.utcnow)
    predicted_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    game = relationship("Game", back_populates="predictions")


class PlayerInjury(Base):
    """Track player injuries for game predictions."""
    __tablename__ = "player_injuries"

    id = Column(Integer, primary_key=True, index=True)
    team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)

    # Player identification
    gsis_id = Column(String(50), index=True)  # NFL player ID
    player_name = Column(String(100))
    position = Column(String(10))

    # Injury details
    primary_injury = Column(String(200))
    secondary_injury = Column(String(200))
    report_status = Column(String(20))  # Out, Questionable, Doubtful
    practice_status = Column(String(50))

    # Impact scoring (calculated)
    position_importance = Column(Float)  # 0-1 scale, QB=1.0, others lower
    injury_severity = Column(Float)  # 0-1 scale, Out=1.0, Questionable=0.3
    impact_score = Column(Float)  # Combined position_importance * injury_severity

    date_modified = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    team = relationship("Team")


class TeamInjuryReport(Base):
    """Aggregate injury report for team per week."""
    __tablename__ = "team_injury_reports"

    id = Column(Integer, primary_key=True, index=True)
    team_id = Column(Integer, ForeignKey("teams.id"), nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)

    # Aggregate metrics
    total_injuries = Column(Integer, default=0)
    key_injuries_out = Column(Integer, default=0)  # Out status
    key_injuries_questionable = Column(Integer, default=0)

    # Position-specific counts
    qb_out = Column(Integer, default=0)
    rb_out = Column(Integer, default=0)
    wr_out = Column(Integer, default=0)
    te_out = Column(Integer, default=0)
    ol_out = Column(Integer, default=0)  # Offensive line
    dl_out = Column(Integer, default=0)  # Defensive line
    lb_out = Column(Integer, default=0)
    db_out = Column(Integer, default=0)  # Defensive backs (CB, S)

    # Overall impact score (0-10 scale)
    total_impact_score = Column(Float, default=0.0)
    offensive_impact = Column(Float, default=0.0)
    defensive_impact = Column(Float, default=0.0)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    team = relationship("Team")


class Stadium(Base):
    """Stadium characteristics and park factors."""
    __tablename__ = "stadiums"

    id = Column(Integer, primary_key=True, index=True)
    stadium_name = Column(String(200), unique=True, nullable=False, index=True)
    team_abbr = Column(String(5), nullable=False)  # Primary team
    city = Column(String(100))
    state = Column(String(50))

    # Stadium characteristics
    stadium_type = Column(String(20))  # Dome, Outdoor, Retractable
    roof_type = Column(String(20))  # Fixed, Retractable, Open
    surface_type = Column(String(50))  # Grass, Turf, etc.
    elevation_feet = Column(Integer)  # Altitude

    # Coordinates for weather API
    latitude = Column(Float)
    longitude = Column(Float)

    # Park factors (calculated from historical data)
    scoring_factor = Column(Float, default=1.0)  # 1.0 = league average
    home_field_advantage_points = Column(Float, default=0.0)
    passing_factor = Column(Float, default=1.0)
    rushing_factor = Column(Float, default=1.0)

    # Weather impact (for outdoor stadiums)
    weather_impact_cold = Column(Float, default=0.0)  # Points adjustment in cold
    weather_impact_wind = Column(Float, default=0.0)  # Points adjustment in wind

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ModelPerformance(Base):
    """Track model performance metrics."""
    __tablename__ = "model_performance"

    id = Column(Integer, primary_key=True, index=True)
    model_version = Column(String(50), nullable=False, index=True)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, index=True)

    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)

    mean_absolute_error = Column(Float)
    root_mean_squared_error = Column(Float)

    total_predictions = Column(Integer)
    correct_predictions = Column(Integer)

    metrics = Column(JSON)  # Store additional metrics as JSON

    evaluated_at = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
