"""
Analyze why confidence levels are all around 50%
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import joblib
from loguru import logger
import matplotlib.pyplot as plt

def analyze_confidence():
    """Analyze the confidence distribution and investigate the cause."""

    logger.info("=" * 80)
    logger.info("ANALYZING CONFIDENCE LEVELS")
    logger.info("=" * 80)

    # Load predictions
    predictions = pd.read_csv('spread_predictions.csv')

    logger.info(f"\nTotal predictions: {len(predictions)}")

    # Analyze confidence distribution
    logger.info("\nConfidence Level Statistics:")
    logger.info(f"  Mean: {predictions['confidence_level'].mean():.4f}")
    logger.info(f"  Median: {predictions['confidence_level'].median():.4f}")
    logger.info(f"  Min: {predictions['confidence_level'].min():.4f}")
    logger.info(f"  Max: {predictions['confidence_level'].max():.4f}")
    logger.info(f"  Std Dev: {predictions['confidence_level'].std():.4f}")

    # Distribution breakdown
    logger.info("\nConfidence Distribution:")
    bins = [0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    for i in range(len(bins)-1):
        count = ((predictions['confidence_level'] >= bins[i]) &
                (predictions['confidence_level'] < bins[i+1])).sum()
        pct = count / len(predictions) * 100
        logger.info(f"  {bins[i]:.2f} - {bins[i+1]:.2f}: {count} ({pct:.1f}%)")

    # Analyze probability distributions
    logger.info("\n" + "=" * 80)
    logger.info("PROBABILITY ANALYSIS")
    logger.info("=" * 80)

    logger.info(f"\nHome Cover Probability:")
    logger.info(f"  Mean: {predictions['prob_home_covers'].mean():.4f}")
    logger.info(f"  Median: {predictions['prob_home_covers'].median():.4f}")
    logger.info(f"  Min: {predictions['prob_home_covers'].min():.4f}")
    logger.info(f"  Max: {predictions['prob_home_covers'].max():.4f}")
    logger.info(f"  Std Dev: {predictions['prob_home_covers'].std():.4f}")

    # Check if model is too conservative
    logger.info("\n" + "=" * 80)
    logger.info("INVESTIGATING THE ISSUE")
    logger.info("=" * 80)

    # Count predictions close to 50%
    close_to_50 = ((predictions['prob_home_covers'] > 0.45) &
                   (predictions['prob_home_covers'] < 0.55)).sum()

    logger.info(f"\nPredictions between 45-55%: {close_to_50} ({close_to_50/len(predictions)*100:.1f}%)")

    # Load the model to inspect
    logger.info("\n" + "=" * 80)
    logger.info("MODEL INSPECTION")
    logger.info("=" * 80)

    model_data = joblib.load('models/spread_predictor_model.pkl')
    model = model_data['model']

    # Check if it's calibrated
    logger.info(f"\nModel type: {type(model).__name__}")

    if hasattr(model, 'base_estimator'):
        logger.info("Model is calibrated (CalibratedClassifierCV)")
        logger.info(f"Base estimator: {type(model.base_estimator).__name__}")
        logger.info(f"Calibration method: {model.method}")
        logger.info(f"Number of calibrators: {len(model.calibrated_classifiers_)}")

    # Analyze completed games to see if this is just calibration being too aggressive
    completed = predictions[predictions['actual_cover'].notna()].copy()

    if len(completed) > 0:
        logger.info("\n" + "=" * 80)
        logger.info("PERFORMANCE BY CONFIDENCE LEVEL")
        logger.info("=" * 80)

        # Bucket by confidence
        for threshold in [0.50, 0.55, 0.60, 0.65, 0.70]:
            high_conf = completed[completed['confidence_level'] >= threshold]
            if len(high_conf) > 0:
                accuracy = high_conf['correct'].mean()
                logger.info(f"\nConfidence >= {threshold:.2f} (n={len(high_conf)}):")
                logger.info(f"  Accuracy: {accuracy*100:.1f}%")

    # Check what happens before calibration
    logger.info("\n" + "=" * 80)
    logger.info("RECOMMENDATION")
    logger.info("=" * 80)

    if predictions['prob_home_covers'].std() < 0.1:
        logger.warning("\n[ISSUE IDENTIFIED] Very low probability variance!")
        logger.warning("The calibration is compressing probabilities too much.")
        logger.info("\nPossible causes:")
        logger.info("  1. Isotonic calibration is too aggressive for this dataset")
        logger.info("  2. The base model probabilities are already well-calibrated")
        logger.info("  3. Cross-validation during calibration is overfitting")

        logger.info("\nSuggestions:")
        logger.info("  1. Try sigmoid calibration instead of isotonic:")
        logger.info("     Edit spread_predictor.py line 419: method='sigmoid'")
        logger.info("  2. Disable calibration entirely:")
        logger.info("     Run: python spread_predictor.py --no-calibration")
        logger.info("  3. Use raw XGBoost probabilities which may be more spread out")
    else:
        logger.success("\nProbabilities have reasonable variance")
        logger.info("Confidence levels look acceptable")

    # Sample high vs low confidence predictions
    logger.info("\n" + "=" * 80)
    logger.info("SAMPLE PREDICTIONS")
    logger.info("=" * 80)

    # Most confident
    logger.info("\nMost confident predictions:")
    most_confident = predictions.nlargest(5, 'confidence_level')[
        ['week', 'home_team', 'away_team', 'spread', 'predicted_cover',
         'prob_home_covers', 'confidence_level']
    ]
    print(most_confident.to_string(index=False))

    # Least confident
    logger.info("\nLeast confident predictions:")
    least_confident = predictions.nsmallest(5, 'confidence_level')[
        ['week', 'home_team', 'away_team', 'spread', 'predicted_cover',
         'prob_home_covers', 'confidence_level']
    ]
    print(least_confident.to_string(index=False))

    logger.info("\n" + "=" * 80)


if __name__ == "__main__":
    analyze_confidence()
