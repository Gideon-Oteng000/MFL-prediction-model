"""
Collect weather data for NFL games using OpenWeather API.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.connection import SessionLocal
from src.models.nfl_models import Game, Stadium
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY')
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_stadium_for_game(db: Session, game):
    """Get stadium information for a game."""
    # Query stadium by the game's stadium name
    stadium = db.query(Stadium).filter(
        Stadium.stadium_name == game.stadium
    ).first()

    return stadium


def fetch_weather_data(latitude, longitude, game_date):
    """
    Fetch weather data from OpenWeather API.
    Note: Free tier only provides current weather, not historical.
    For future games, we can get current/forecast weather.
    """
    if not OPENWEATHER_API_KEY:
        logger.error("OpenWeather API key not found in environment variables")
        return None

    try:
        # For future games (within 5 days), use forecast
        days_until_game = (game_date - datetime.now()).days

        if -1 <= days_until_game <= 5:
            # Use current weather API (best we can do with free tier)
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': OPENWEATHER_API_KEY,
                'units': 'imperial'  # Fahrenheit
            }

            response = requests.get(OPENWEATHER_BASE_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            weather_data = {
                'temperature': data['main']['temp'],
                'feels_like': data['main']['feels_like'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'],
                'wind_direction': data['wind'].get('deg', 0),
                'weather_main': data['weather'][0]['main'],
                'weather_description': data['weather'][0]['description'],
                'clouds': data.get('clouds', {}).get('all', 0),
                'visibility': data.get('visibility', 10000),
                'precipitation': data.get('rain', {}).get('1h', 0) + data.get('snow', {}).get('1h', 0),
                'fetched_at': datetime.now().isoformat()
            }

            return weather_data
        else:
            # Historical weather requires paid API
            logger.warning(f"Game date {game_date} is not within forecast range. Historical weather requires paid API.")
            return None

    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching weather data: {e}")
        return None


def collect_weather_for_upcoming_games(db: Session, days_ahead=7):
    """
    Collect weather data for upcoming games (next 7 days).
    """
    logger.info(f"Collecting weather data for games in next {days_ahead} days...")

    # Get upcoming games
    today = datetime.now()
    future_date = today + timedelta(days=days_ahead)

    upcoming_games = db.query(Game).filter(
        and_(
            Game.game_date >= today,
            Game.game_date <= future_date,
            Game.is_finished == False
        )
    ).all()

    logger.info(f"Found {len(upcoming_games)} upcoming games")

    weather_collected = 0
    weather_skipped = 0

    for game in upcoming_games:
        # Get stadium
        stadium = get_stadium_for_game(db, game)

        if not stadium:
            logger.warning(f"Stadium not found for game {game.game_id}: {game.stadium}")
            weather_skipped += 1
            continue

        # Skip if dome (weather doesn't matter)
        if stadium.stadium_type == "Dome":
            logger.debug(f"Skipping weather for dome stadium: {stadium.stadium_name}")
            game.weather = {'type': 'dome', 'note': 'Indoor stadium, weather not applicable'}
            weather_skipped += 1
            continue

        # Check if we need coordinates
        if not stadium.latitude or not stadium.longitude:
            logger.warning(f"Coordinates missing for stadium: {stadium.stadium_name}")
            weather_skipped += 1
            continue

        # Fetch weather
        weather_data = fetch_weather_data(
            stadium.latitude,
            stadium.longitude,
            game.game_date
        )

        if weather_data:
            # Store weather data in game
            game.weather = weather_data
            weather_collected += 1
            logger.info(f"Weather collected for {game.game_id}: {weather_data['temperature']}°F, {weather_data['weather_description']}")
        else:
            weather_skipped += 1

    db.commit()

    logger.success(f"Weather collection complete: {weather_collected} collected, {weather_skipped} skipped")
    return weather_collected, weather_skipped


def update_weather_for_game(db: Session, game_id):
    """
    Update weather data for a specific game.
    Useful for refreshing weather closer to game time.
    """
    game = db.query(Game).filter(Game.game_id == game_id).first()

    if not game:
        logger.error(f"Game not found: {game_id}")
        return False

    stadium = get_stadium_for_game(db, game)

    if not stadium:
        logger.error(f"Stadium not found for game: {game_id}")
        return False

    if stadium.stadium_type == "Dome":
        game.weather = {'type': 'dome', 'note': 'Indoor stadium, weather not applicable'}
        db.commit()
        logger.info(f"Game {game_id} is in a dome")
        return True

    weather_data = fetch_weather_data(
        stadium.latitude,
        stadium.longitude,
        game.game_date
    )

    if weather_data:
        game.weather = weather_data
        db.commit()
        logger.success(f"Weather updated for {game_id}")
        return True

    return False


def main(days_ahead=7):
    """Main weather collection pipeline."""
    logger.info("=" * 60)
    logger.info("NFL WEATHER DATA COLLECTION")
    logger.info(f"Collecting weather for games in next {days_ahead} days")
    logger.info("=" * 60)

    if not OPENWEATHER_API_KEY:
        logger.error("OpenWeather API key not configured!")
        logger.error("Please add OPENWEATHER_API_KEY to your .env file")
        return

    db = SessionLocal()

    try:
        weather_collected, weather_skipped = collect_weather_for_upcoming_games(db, days_ahead)

        logger.info("=" * 60)
        logger.info("WEATHER COLLECTION SUMMARY")
        logger.info(f"  Collected: {weather_collected}")
        logger.info(f"  Skipped: {weather_skipped}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error in weather collection: {e}")
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    import sys

    days = 7
    if len(sys.argv) > 1:
        try:
            days = int(sys.argv[1])
        except ValueError:
            print("Usage: python collect_weather.py [days_ahead]")
            print("Example: python collect_weather.py 14")
            sys.exit(1)

    main(days_ahead=days)
