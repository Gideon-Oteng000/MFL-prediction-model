"""
Wrapper script to run predictions with correct Python path.
Usage: python predict.py [week] [season]
"""
import sys
import os

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the prediction script
from src.predictions.predict_games import main

if __name__ == "__main__":
    week = None
    season = None

    if len(sys.argv) > 1:
        try:
            week = int(sys.argv[1])
            if len(sys.argv) > 2:
                season = int(sys.argv[2])
        except ValueError:
            print("Usage: python predict.py [week] [season]")
            print("Example: python predict.py 7 2025")
            sys.exit(1)

    main(week=week, season=season)
