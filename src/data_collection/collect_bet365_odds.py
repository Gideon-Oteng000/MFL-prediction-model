"""
Collect Pinnacle Odds for NFL Games

This module fetches NFL betting odds from Pinnacle (sharpest sportsbook) and
updates the spreads in the database. The spread predictor will automatically use these odds.

SETUP REQUIRED:
1. Get The Odds API key (free tier available)
2. Set API key in .env file: ODDS_API_KEY=your_key_here
3. Run this script before generating spread predictions

NOTE: Pinnacle is used instead of Bet365 because:
- Bet365 is not available through The Odds API
- Pinnacle is known as the sharpest book (best odds, lowest margins)
- Pinnacle odds are typically very close to or better than Bet365
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
from datetime import datetime
from sqlalchemy.orm import Session
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Team
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# API Configuration
ODDS_API_KEY = os.getenv('ODDS_API_KEY')  # The Odds API key
ODDS_API_BASE = "https://api.the-odds-api.com/v4"


def fetch_pinnacle_odds():
    """
    Fetch NFL odds from Pinnacle via The Odds API.

    Returns:
        List of games with odds data
    """
    if not ODDS_API_KEY:
        logger.error("ODDS_API_KEY not found in .env file")
        logger.info("To use Pinnacle odds:")
        logger.info("1. Sign up at https://the-odds-api.com/")
        logger.info("2. Add ODDS_API_KEY=your_key to .env file")
        logger.info("3. Run this script to update odds")
        return []

    logger.info("Fetching NFL odds from Pinnacle (sharpest sportsbook)...")

    try:
        # Fetch NFL odds from Pinnacle
        url = f"{ODDS_API_BASE}/sports/americanfootball_nfl/odds/"
        params = {
            'apiKey': ODDS_API_KEY,
            'regions': 'us',
            'markets': 'spreads,totals',
            'oddsFormat': 'american',
            'bookmakers': 'pinnacle'  # Pinnacle - sharpest book
        }

        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        games = response.json()
        logger.success(f"Fetched odds for {len(games)} games")

        # Log remaining API requests
        remaining = response.headers.get('x-requests-remaining')
        if remaining:
            logger.info(f"API requests remaining: {remaining}")

        return games

    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching odds: {e}")
        return []


def parse_game_teams(api_game):
    """
    Parse team abbreviations from The Odds API format.

    Args:
        api_game: Game data from API

    Returns:
        Tuple of (home_team, away_team) abbreviations
    """
    # The Odds API uses full team names, need to map to abbreviations
    team_mapping = {
        'Arizona Cardinals': 'ARI',
        'Atlanta Falcons': 'ATL',
        'Baltimore Ravens': 'BAL',
        'Buffalo Bills': 'BUF',
        'Carolina Panthers': 'CAR',
        'Chicago Bears': 'CHI',
        'Cincinnati Bengals': 'CIN',
        'Cleveland Browns': 'CLE',
        'Dallas Cowboys': 'DAL',
        'Denver Broncos': 'DEN',
        'Detroit Lions': 'DET',
        'Green Bay Packers': 'GB',
        'Houston Texans': 'HOU',
        'Indianapolis Colts': 'IND',
        'Jacksonville Jaguars': 'JAX',
        'Kansas City Chiefs': 'KC',
        'Las Vegas Raiders': 'LV',
        'Los Angeles Chargers': 'LAC',
        'Los Angeles Rams': 'LA',
        'Miami Dolphins': 'MIA',
        'Minnesota Vikings': 'MIN',
        'New England Patriots': 'NE',
        'New Orleans Saints': 'NO',
        'New York Giants': 'NYG',
        'New York Jets': 'NYJ',
        'Philadelphia Eagles': 'PHI',
        'Pittsburgh Steelers': 'PIT',
        'San Francisco 49ers': 'SF',
        'Seattle Seahawks': 'SEA',
        'Tampa Bay Buccaneers': 'TB',
        'Tennessee Titans': 'TEN',
        'Washington Commanders': 'WAS'
    }

    home_team = team_mapping.get(api_game.get('home_team', ''))
    away_team = team_mapping.get(api_game.get('away_team', ''))

    return home_team, away_team


def extract_pinnacle_odds(api_game):
    """
    Extract Pinnacle spread and total from API response.

    Args:
        api_game: Game data from API

    Returns:
        Dictionary with spread and total
    """
    odds_data = {
        'home_spread': None,
        'total_line': None
    }

    # Find Pinnacle bookmaker
    bookmakers = api_game.get('bookmakers', [])
    pinnacle_data = None

    for bookmaker in bookmakers:
        if bookmaker.get('key') == 'pinnacle':
            pinnacle_data = bookmaker
            break

    if not pinnacle_data:
        return odds_data

    # Extract markets
    markets = pinnacle_data.get('markets', [])

    for market in markets:
        if market.get('key') == 'spreads':
            # Get spread for home team
            outcomes = market.get('outcomes', [])
            for outcome in outcomes:
                if outcome.get('name') == api_game.get('home_team'):
                    odds_data['home_spread'] = outcome.get('point')
                    break

        elif market.get('key') == 'totals':
            # Get over/under total
            outcomes = market.get('outcomes', [])
            if outcomes:
                odds_data['total_line'] = outcomes[0].get('point')

    return odds_data


def update_game_odds(db: Session, odds_data_list):
    """
    Update game odds in the database.

    Args:
        db: Database session
        odds_data_list: List of games with odds from API

    Returns:
        Count of updated games
    """
    logger.info("Updating game odds in database...")

    updated_count = 0
    not_found_count = 0

    for api_game in odds_data_list:
        # Parse teams
        home_team_abbr, away_team_abbr = parse_game_teams(api_game)

        if not home_team_abbr or not away_team_abbr:
            logger.warning(f"Could not map teams: {api_game.get('home_team')} vs {api_game.get('away_team')}")
            not_found_count += 1
            continue

        # Find game in database
        # Match by teams and approximate date (within next 14 days)
        home_team = db.query(Team).filter(Team.team_abbr == home_team_abbr).first()
        away_team = db.query(Team).filter(Team.team_abbr == away_team_abbr).first()

        if not home_team or not away_team:
            logger.warning(f"Teams not found in DB: {home_team_abbr}, {away_team_abbr}")
            not_found_count += 1
            continue

        # Find the game (look for upcoming games with these teams)
        game = db.query(Game).filter(
            Game.home_team_id == home_team.id,
            Game.away_team_id == away_team.id,
            Game.is_finished == False
        ).order_by(Game.game_date).first()

        if not game:
            logger.warning(f"Game not found in DB: {home_team_abbr} (home) vs {away_team_abbr} (away)")
            not_found_count += 1
            continue

        # Extract Pinnacle odds
        odds_data = extract_pinnacle_odds(api_game)

        if odds_data['home_spread'] is None and odds_data['total_line'] is None:
            logger.warning(f"  No Pinnacle odds available for this game yet")
            not_found_count += 1
            continue

        if odds_data['home_spread'] is not None:
            game.home_spread = odds_data['home_spread']
            logger.info(f"  Updated {game.game_id}: Pinnacle spread = {odds_data['home_spread']}")
            updated_count += 1

        if odds_data['total_line'] is not None:
            game.total_line = odds_data['total_line']

    db.commit()
    logger.success(f"Updated {updated_count} games with Bet365 odds")
    logger.info(f"{not_found_count} games not found or not matched")

    return updated_count


def main():
    """Main pipeline to fetch and update Pinnacle odds."""
    logger.info("=" * 60)
    logger.info("PINNACLE ODDS UPDATE")
    logger.info("=" * 60)

    # Fetch odds from API
    odds_data = fetch_pinnacle_odds()

    if not odds_data:
        logger.warning("No odds data retrieved")
        return

    # Update database
    db = SessionLocal()
    try:
        updated = update_game_odds(db, odds_data)

        logger.info("=" * 60)
        logger.info(f"Pinnacle odds updated for {updated} games")
        logger.info("Run spread_predictor_live.py to generate predictions")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error updating odds: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
