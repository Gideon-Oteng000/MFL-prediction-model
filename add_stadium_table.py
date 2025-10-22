"""
Add stadium table and populate with NFL stadium data.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.database.connection import SessionLocal, engine
from src.models.nfl_models import Stadium, Base
from loguru import logger

# NFL Stadium data (2021-2025)
STADIUM_DATA = [
    # AFC East
    {"stadium_name": "Highmark Stadium", "team_abbr": "BUF", "city": "Orchard Park", "state": "NY",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "A-Turf Titan", "elevation_feet": 623,
     "latitude": 42.7738, "longitude": -78.7870},
    {"stadium_name": "Hard Rock Stadium", "team_abbr": "MIA", "city": "Miami Gardens", "state": "FL",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Bermuda Grass", "elevation_feet": 7,
     "latitude": 25.9580, "longitude": -80.2389},
    {"stadium_name": "Gillette Stadium", "team_abbr": "NE", "city": "Foxborough", "state": "MA",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "FieldTurf", "elevation_feet": 151,
     "latitude": 42.0909, "longitude": -71.2643},
    {"stadium_name": "MetLife Stadium", "team_abbr": "NYJ", "city": "East Rutherford", "state": "NJ",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "FieldTurf", "elevation_feet": 10,
     "latitude": 40.8135, "longitude": -74.0745},

    # AFC North
    {"stadium_name": "M&T Bank Stadium", "team_abbr": "BAL", "city": "Baltimore", "state": "MD",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Sportexe Momentum Turf", "elevation_feet": 63,
     "latitude": 39.2780, "longitude": -76.6227},
    {"stadium_name": "Paycor Stadium", "team_abbr": "CIN", "city": "Cincinnati", "state": "OH",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "FieldTurf", "elevation_feet": 482,
     "latitude": 39.0954, "longitude": -84.5160},
    {"stadium_name": "FirstEnergy Stadium", "team_abbr": "CLE", "city": "Cleveland", "state": "OH",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Kentucky Bluegrass", "elevation_feet": 653,
     "latitude": 41.5061, "longitude": -81.6995},
    {"stadium_name": "Acrisure Stadium", "team_abbr": "PIT", "city": "Pittsburgh", "state": "PA",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Kentucky Bluegrass", "elevation_feet": 764,
     "latitude": 40.4468, "longitude": -80.0158},

    # AFC South
    {"stadium_name": "NRG Stadium", "team_abbr": "HOU", "city": "Houston", "state": "TX",
     "stadium_type": "Retractable", "roof_type": "Retractable", "surface_type": "Hellas Matrix Turf", "elevation_feet": 43,
     "latitude": 29.6847, "longitude": -95.4107},
    {"stadium_name": "Lucas Oil Stadium", "team_abbr": "IND", "city": "Indianapolis", "state": "IN",
     "stadium_type": "Retractable", "roof_type": "Retractable", "surface_type": "FieldTurf", "elevation_feet": 715,
     "latitude": 39.7601, "longitude": -86.1639},
    {"stadium_name": "TIAA Bank Field", "team_abbr": "JAX", "city": "Jacksonville", "state": "FL",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 16,
     "latitude": 30.3239, "longitude": -81.6373},
    {"stadium_name": "Nissan Stadium", "team_abbr": "TEN", "city": "Nashville", "state": "TN",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 440,
     "latitude": 36.1665, "longitude": -86.7713},

    # AFC West
    {"stadium_name": "Empower Field at Mile High", "team_abbr": "DEN", "city": "Denver", "state": "CO",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Kentucky Bluegrass", "elevation_feet": 5280,
     "latitude": 39.7439, "longitude": -105.0201},
    {"stadium_name": "Arrowhead Stadium", "team_abbr": "KC", "city": "Kansas City", "state": "MO",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 910,
     "latitude": 39.0489, "longitude": -94.4839},
    {"stadium_name": "Allegiant Stadium", "team_abbr": "LV", "city": "Las Vegas", "state": "NV",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "Hellas Matrix Turf", "elevation_feet": 2001,
     "latitude": 36.0908, "longitude": -115.1836},
    {"stadium_name": "SoFi Stadium", "team_abbr": "LA", "city": "Inglewood", "state": "CA",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "Matrix Turf", "elevation_feet": 123,
     "latitude": 33.9535, "longitude": -118.3392},

    # NFC East
    {"stadium_name": "AT&T Stadium", "team_abbr": "DAL", "city": "Arlington", "state": "TX",
     "stadium_type": "Retractable", "roof_type": "Retractable", "surface_type": "Matrix Turf", "elevation_feet": 551,
     "latitude": 32.7473, "longitude": -97.0945},
    {"stadium_name": "MetLife Stadium", "team_abbr": "NYG", "city": "East Rutherford", "state": "NJ",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "FieldTurf", "elevation_feet": 10,
     "latitude": 40.8135, "longitude": -74.0745},
    {"stadium_name": "Lincoln Financial Field", "team_abbr": "PHI", "city": "Philadelphia", "state": "PA",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 30,
     "latitude": 39.9008, "longitude": -75.1675},
    {"stadium_name": "FedExField", "team_abbr": "WAS", "city": "Landover", "state": "MD",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Latitude 36 Bermuda Grass", "elevation_feet": 50,
     "latitude": 38.9076, "longitude": -76.8645},

    # NFC North
    {"stadium_name": "Soldier Field", "team_abbr": "CHI", "city": "Chicago", "state": "IL",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Bermuda Grass", "elevation_feet": 597,
     "latitude": 41.8623, "longitude": -87.6167},
    {"stadium_name": "Ford Field", "team_abbr": "DET", "city": "Detroit", "state": "MI",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "FieldTurf", "elevation_feet": 600,
     "latitude": 42.3400, "longitude": -83.0456},
    {"stadium_name": "Lambeau Field", "team_abbr": "GB", "city": "Green Bay", "state": "WI",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Kentucky Bluegrass", "elevation_feet": 640,
     "latitude": 44.5013, "longitude": -88.0622},
    {"stadium_name": "U.S. Bank Stadium", "team_abbr": "MIN", "city": "Minneapolis", "state": "MN",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "FieldTurf", "elevation_feet": 830,
     "latitude": 44.9738, "longitude": -93.2575},

    # NFC South
    {"stadium_name": "Mercedes-Benz Stadium", "team_abbr": "ATL", "city": "Atlanta", "state": "GA",
     "stadium_type": "Retractable", "roof_type": "Retractable", "surface_type": "FieldTurf", "elevation_feet": 1050,
     "latitude": 33.7553, "longitude": -84.4006},
    {"stadium_name": "Bank of America Stadium", "team_abbr": "CAR", "city": "Charlotte", "state": "NC",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Bermuda Grass", "elevation_feet": 700,
     "latitude": 35.2258, "longitude": -80.8528},
    {"stadium_name": "Caesars Superdome", "team_abbr": "NO", "city": "New Orleans", "state": "LA",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "UBU Speed S5-M", "elevation_feet": 7,
     "latitude": 29.9511, "longitude": -90.0812},
    {"stadium_name": "Raymond James Stadium", "team_abbr": "TB", "city": "Tampa", "state": "FL",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 15,
     "latitude": 27.9759, "longitude": -82.5033},

    # NFC West
    {"stadium_name": "State Farm Stadium", "team_abbr": "ARI", "city": "Glendale", "state": "AZ",
     "stadium_type": "Retractable", "roof_type": "Retractable", "surface_type": "Tifway 419 Bermuda Grass", "elevation_feet": 1135,
     "latitude": 33.5276, "longitude": -112.2626},
    {"stadium_name": "SoFi Stadium", "team_abbr": "LAC", "city": "Inglewood", "state": "CA",
     "stadium_type": "Dome", "roof_type": "Fixed", "surface_type": "Matrix Turf", "elevation_feet": 123,
     "latitude": 33.9535, "longitude": -118.3392},
    {"stadium_name": "Levi's Stadium", "team_abbr": "SF", "city": "Santa Clara", "state": "CA",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "Bermuda Grass", "elevation_feet": 43,
     "latitude": 37.4032, "longitude": -121.9700},
    {"stadium_name": "Lumen Field", "team_abbr": "SEA", "city": "Seattle", "state": "WA",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "FieldTurf", "elevation_feet": 10,
     "latitude": 47.5952, "longitude": -122.3316},

    # Historical/Alternate Stadiums
    {"stadium_name": "New Era Field", "team_abbr": "BUF", "city": "Orchard Park", "state": "NY",
     "stadium_type": "Outdoor", "roof_type": "Open", "surface_type": "A-Turf Titan", "elevation_feet": 623,
     "latitude": 42.7738, "longitude": -78.7870},
]


def create_stadium_table():
    """Create stadium table."""
    logger.info("Creating stadium table...")
    Base.metadata.create_all(bind=engine, tables=[Stadium.__table__])
    logger.success("Stadium table created")


def populate_stadiums():
    """Populate stadium table with NFL stadium data."""
    logger.info("Populating stadium data...")

    db = SessionLocal()

    try:
        added_count = 0
        updated_count = 0
        skipped_count = 0

        for stadium_data in STADIUM_DATA:
            # Check if stadium exists
            existing = db.query(Stadium).filter(
                Stadium.stadium_name == stadium_data["stadium_name"]
            ).first()

            if existing:
                # Skip if same stadium/team combo already exists
                if existing.team_abbr == stadium_data["team_abbr"]:
                    skipped_count += 1
                    continue
                # Otherwise update
                for key, value in stadium_data.items():
                    if key not in ['team_abbr']:  # Don't override team
                        setattr(existing, key, value)
                updated_count += 1
            else:
                # Add new
                stadium = Stadium(**stadium_data)
                db.add(stadium)
                added_count += 1
                db.flush()  # Flush immediately to catch duplicates early

        db.commit()
        logger.success(f"Added {added_count} new stadiums, updated {updated_count} existing stadiums, skipped {skipped_count} duplicates")

    except Exception as e:
        logger.error(f"Error populating stadiums: {e}")
        db.rollback()
        raise
    finally:
        db.close()


def main():
    """Main execution."""
    logger.info("=" * 60)
    logger.info("ADDING STADIUM TABLE")
    logger.info("=" * 60)

    create_stadium_table()
    populate_stadiums()

    logger.success("Stadium table setup complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
