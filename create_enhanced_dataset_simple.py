"""
Simple script to create enhanced NFL dataset with all features.
"""
import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team, TeamStats
from src.models.advanced_stats import AdvancedTeamStats
from loguru import logger


logger.info("Creating Enhanced NFL Dataset")
logger.info("=" * 60)

# Load from database
db = SessionLocal()

# Games
logger.info("Loading games...")
games = pd.read_sql(db.query(Game).statement, db.bind)

# Teams
logger.info("Loading teams...")
teams = pd.read_sql(db.query(Team).statement, db.bind)

# Team Stats
logger.info("Loading team stats...")
team_stats = pd.read_sql(db.query(TeamStats).statement, db.bind)

# Advanced Stats
logger.info("Loading advanced stats...")
adv_stats = pd.read_sql(db.query(AdvancedTeamStats).statement, db.bind)

db.close()

logger.info(f"Loaded: {len(games)} games, {len(teams)} teams")

# Load environmental data
try:
    env_data = pd.read_csv('data/raw/environmental_2021_2024.csv')
    logger.info(f"Loaded environmental data: {len(env_data)} records")
except:
    env_data = pd.DataFrame()
    logger.warning("No environmental data found")

# Merge teams info
logger.info("Merging team information...")
games = games.merge(teams[['id', 'team_abbr', 'division', 'conference']],
                    left_on='home_team_id', right_on='id', suffixes=('', '_home'))
games.rename(columns={'team_abbr': 'home_team', 'division': 'home_division', 'conference': 'home_conf'}, inplace=True)
games.drop(columns=['id_home'], inplace=True)

games = games.merge(teams[['id', 'team_abbr', 'division', 'conference']],
                    left_on='away_team_id', right_on='id', suffixes=('', '_away'))
games.rename(columns={'team_abbr': 'away_team', 'division': 'away_division', 'conference': 'away_conf'}, inplace=True)
games.drop(columns=['id'], inplace=True)

# Add derived features
logger.info("Adding derived features...")
games['divisional_game'] = (games['home_division'] == games['away_division']).astype(int)
games['conference_game'] = (games['home_conf'] == games['away_conf']).astype(int)
games['game_date'] = pd.to_datetime(games['game_date'])
games['day_of_week'] = games['game_date'].dt.dayofweek
games['prime_time'] = ((games['day_of_week'] == 3) | (games['day_of_week'] == 6) | (games['day_of_week'] == 0)).astype(int)

# Merge home team stats
logger.info("Merging home team stats...")
home_stats = team_stats.add_prefix('home_')
home_stats.rename(columns={'home_team_id': 'home_team_id', 'home_season': 'season', 'home_week': 'week'}, inplace=True)
games = games.merge(home_stats, on=['home_team_id', 'season', 'week'], how='left')

# Merge away team stats
logger.info("Merging away team stats...")
away_stats = team_stats.add_prefix('away_')
away_stats.rename(columns={'away_team_id': 'away_team_id', 'away_season': 'season', 'away_week': 'week'}, inplace=True)
games = games.merge(away_stats, on=['away_team_id', 'season', 'week'], how='left')

# Merge home advanced stats
logger.info("Merging home advanced stats...")
home_adv = adv_stats.add_prefix('home_adv_')
home_adv.rename(columns={'home_adv_team_id': 'home_team_id', 'home_adv_season': 'season', 'home_adv_week': 'week'}, inplace=True)
games = games.merge(home_adv, on=['home_team_id', 'season', 'week'], how='left')

# Merge away advanced stats
logger.info("Merging away advanced stats...")
away_adv = adv_stats.add_prefix('away_adv_')
away_adv.rename(columns={'away_adv_team_id': 'away_team_id', 'away_adv_season': 'season', 'away_adv_week': 'week'}, inplace=True)
games = games.merge(away_adv, on=['away_team_id', 'season', 'week'], how='left')

# Merge environmental
if len(env_data) > 0:
    logger.info("Merging environmental data...")
    games = games.merge(env_data, on='game_id', how='left')

# Calculate ELO ratings
logger.info("Calculating ELO ratings...")
K = 20
HOME_ADV = 100
elo_ratings = {}
elo_history = []

for _, game in games.sort_values('game_date').iterrows():
    if pd.notna(game['home_score']) and game['is_finished']:
        home_id = game['home_team_id']
        away_id = game['away_team_id']

        home_elo = elo_ratings.get(home_id, 1500)
        away_elo = elo_ratings.get(away_id, 1500)

        home_expected = 1 / (1 + 10 ** ((away_elo - home_elo - HOME_ADV) / 400))
        home_actual = 1 if game['home_score'] > game['away_score'] else (0.5 if game['home_score'] == game['away_score'] else 0)

        elo_history.append({
            'game_id': game['game_id'],
            'home_elo': home_elo,
            'away_elo': away_elo,
            'elo_diff': home_elo - away_elo
        })

        elo_ratings[home_id] = home_elo + K * (home_actual - home_expected)
        elo_ratings[away_id] = away_elo + K * ((1 - home_actual) - (1 - home_expected))

elo_df = pd.DataFrame(elo_history)
games = games.merge(elo_df, on='game_id', how='left')

# Save
output_file = 'nfl_historical_full_features.csv'
games.to_csv(output_file, index=False)

logger.success(f"Dataset created: {output_file}")
logger.info(f"Shape: {games.shape}")
logger.info(f"Columns: {len(games.columns)}")
logger.info(f"Date range: {games['game_date'].min()} to {games['game_date'].max()}")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Total games: {len(games)}")
print(f"Total features: {len(games.columns)}")
print(f"Seasons: {sorted(games['season'].unique())}")
print(f"Missing values per column:")
missing = games.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False).head(20)
for col, count in missing.items():
    print(f"  {col}: {count} ({count/len(games)*100:.1f}%)")
print("=" * 60)
print(f"\nDataset saved to: {output_file}")
