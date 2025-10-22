"""
Database initialization script.
Creates the PostgreSQL database and all tables.
"""
import os
import sys
from dotenv import load_dotenv
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

# Load environment variables
load_dotenv()

# Import database components
from src.database.connection import Base, engine, DATABASE_URL
from src.models.nfl_models import Team, Game, TeamStats, Prediction, ModelPerformance


def create_database():
    """Create the database if it doesn't exist."""
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME", "nfl_predictions")
    db_user = os.getenv("DB_USER", "postgres")
    db_password = os.getenv("DB_PASSWORD", "")

    try:
        # Connect to PostgreSQL server (default database)
        conn = psycopg2.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_password,
            database="postgres"
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()

        # Check if database exists
        cursor.execute(
            "SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s",
            (db_name,)
        )
        exists = cursor.fetchone()

        if not exists:
            cursor.execute(f'CREATE DATABASE {db_name}')
            print(f"Database '{db_name}' created successfully!")
        else:
            print(f"Database '{db_name}' already exists.")

        cursor.close()
        conn.close()

    except psycopg2.Error as e:
        print(f"Error creating database: {e}")
        sys.exit(1)


def create_tables():
    """Create all tables in the database."""
    try:
        Base.metadata.create_all(bind=engine)
        print("All tables created successfully!")

        # Print created tables
        print("\nCreated tables:")
        for table in Base.metadata.sorted_tables:
            print(f"  - {table.name}")

    except Exception as e:
        print(f"Error creating tables: {e}")
        sys.exit(1)


def main():
    """Main initialization function."""
    print("=" * 50)
    print("NFL Prediction Model - Database Initialization")
    print("=" * 50)
    print()

    # Step 1: Create database
    print("Step 1: Creating database...")
    create_database()
    print()

    # Step 2: Create tables
    print("Step 2: Creating tables...")
    create_tables()
    print()

    print("=" * 50)
    print("Database initialization complete!")
    print("=" * 50)
    print()
    print("Next steps:")
    print("1. Verify your PostgreSQL credentials in .env file")
    print("2. Run data collection scripts to populate the database")
    print("3. Start building your prediction models")


if __name__ == "__main__":
    main()
