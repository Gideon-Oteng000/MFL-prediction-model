"""
Create the advanced stats table in the database.
"""
from src.database.connection import Base, engine
from src.models.nfl_models import Team  # Import to ensure table exists
from src.models.advanced_stats import AdvancedTeamStats

def main():
    print("Creating advanced_team_stats table...")
    Base.metadata.create_all(bind=engine)
    print("Table created successfully!")

if __name__ == "__main__":
    main()
