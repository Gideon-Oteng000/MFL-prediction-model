"""
Weekly update script - Run every Monday to retrain model with latest data.
This ensures the model learns from the current season.

Usage: python weekly_update.py
"""
import sys
import os
from datetime import datetime
import subprocess

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loguru import logger

def run_step(step_num, total_steps, description, command):
    """Run a command and handle errors."""
    logger.info(f"\n[{step_num}/{total_steps}] {description}...")
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        logger.success(f"✓ {description} complete")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Error in {description}")
        logger.error(f"Error output: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"✗ Unexpected error: {e}")
        return False


def main():
    logger.info("="*60)
    logger.info("WEEKLY MODEL UPDATE - " + datetime.now().strftime("%Y-%m-%d"))
    logger.info("="*60)

    steps_completed = 0
    total_steps = 9  # Increased from 7 to 9

    # Step 1: Collect latest game data
    if run_step(1, total_steps, "Collecting latest game data",
                "python collect_data.py"):
        steps_completed += 1
    else:
        logger.warning("Continuing despite data collection issues...")

    # Step 2: Calculate derived features
    if run_step(2, total_steps, "Calculating derived features",
                "python src/data_collection/calculate_derived_features.py"):
        steps_completed += 1

    # Step 3: Collect enhanced stats
    if run_step(3, total_steps, "Collecting enhanced stats",
                "python src/data_collection/collect_enhanced_stats.py"):
        steps_completed += 1

    # Step 4: Scrape latest NFL injury reports
    if run_step(4, total_steps, "Scraping NFL injury reports",
                "python injury_scraper_v3.py"):
        steps_completed += 1
    else:
        logger.warning("Continuing without scraped injury data...")

    # Step 5: Merge injuries with depth charts (depth-aware scoring)
    if run_step(5, total_steps, "Merging injury data with depth charts",
                "python injury_depth_merger.py"):
        steps_completed += 1
    else:
        logger.warning("Continuing without depth-aware injury scores...")

    # Step 6: Collect injury data (legacy/database)
    if run_step(6, total_steps, "Collecting injury data from database",
                "python src/data_collection/collect_injuries.py"):
        steps_completed += 1
    else:
        logger.warning("Continuing without legacy injury data update...")

    # Step 7: Collect weather data for upcoming games
    if run_step(7, total_steps, "Collecting weather data",
                "python src/data_collection/collect_weather.py 14"):
        steps_completed += 1
    else:
        logger.warning("Continuing without weather data update...")

    # Step 8: Rebuild dataset with new games
    if run_step(8, total_steps, "Rebuilding enhanced dataset",
                "python src/feature_engineering/create_enhanced_dataset.py"):
        steps_completed += 1
    else:
        logger.error("Cannot continue without dataset. Exiting.")
        sys.exit(1)

    # Step 9: Retrain model
    if run_step(9, total_steps, "Retraining model with updated data",
                "python train_quick.py"):
        steps_completed += 1
    else:
        logger.error("Model retraining failed. Exiting.")
        sys.exit(1)

    # Summary
    logger.info("\n" + "="*60)
    if steps_completed == total_steps:
        logger.success("WEEKLY UPDATE COMPLETE!")
        logger.info(f"✓ All {total_steps} steps completed successfully")
    else:
        logger.warning(f"PARTIAL UPDATE: {steps_completed}/{total_steps} steps completed")

    logger.info("Model now includes data through: " + datetime.now().strftime("%Y-%m-%d"))
    logger.info("="*60)

    logger.info("\nNext steps:")
    logger.info("  Run predictions: python predict.py")
    logger.info("  View predictions: ls predictions/")


if __name__ == "__main__":
    main()
