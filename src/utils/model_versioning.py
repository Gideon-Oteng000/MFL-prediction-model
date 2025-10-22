"""
Model versioning system to track model performance over time.
"""
import json
import os
from datetime import datetime
from loguru import logger


class ModelVersionManager:
    """Manages model versions and tracks performance."""

    def __init__(self, versions_file='model_versions.json'):
        self.versions_file = versions_file
        self.versions = self.load_versions()

    def load_versions(self):
        """Load existing version history."""
        if os.path.exists(self.versions_file):
            with open(self.versions_file, 'r') as f:
                return json.load(f)
        return {'versions': [], 'current_version': None}

    def save_versions(self):
        """Save version history to file."""
        with open(self.versions_file, 'w') as f:
            json.dump(self.versions, f, indent=2)

    def add_version(self, train_acc, test_acc, features_used,
                   training_samples, model_type='XGBoost', notes=''):
        """Add a new model version."""
        version_num = len(self.versions['versions']) + 1
        version_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        version_info = {
            'version': version_num,
            'date': version_date,
            'model_type': model_type,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'features_used': features_used,
            'training_samples': training_samples,
            'model_file': f'models/model_v{version_num}_{model_type}.pkl',
            'notes': notes,
            'timestamp': datetime.now().timestamp()
        }

        self.versions['versions'].append(version_info)
        self.versions['current_version'] = version_num
        self.save_versions()

        logger.info(f"✓ Model version {version_num} saved")
        logger.info(f"  Test Accuracy: {test_acc:.4f}")
        logger.info(f"  Training Data: {training_samples} games")

        return version_num

    def get_current_version(self):
        """Get current version info."""
        if self.versions['current_version'] is None:
            return None

        current_v = self.versions['current_version']
        for v in self.versions['versions']:
            if v['version'] == current_v:
                return v
        return None

    def get_version_history(self):
        """Get all version history."""
        return self.versions['versions']

    def compare_versions(self, v1, v2):
        """Compare two versions."""
        versions = {v['version']: v for v in self.versions['versions']}

        if v1 not in versions or v2 not in versions:
            logger.error("Version not found")
            return None

        ver1 = versions[v1]
        ver2 = versions[v2]

        comparison = {
            'v1': v1,
            'v2': v2,
            'accuracy_diff': ver2['test_accuracy'] - ver1['test_accuracy'],
            'sample_diff': ver2['training_samples'] - ver1['training_samples'],
            'date_diff': ver2['date'],
            'v1_acc': ver1['test_accuracy'],
            'v2_acc': ver2['test_accuracy']
        }

        return comparison

    def print_history(self):
        """Print version history."""
        if not self.versions['versions']:
            logger.info("No model versions found")
            return

        print("\n" + "="*80)
        print("MODEL VERSION HISTORY")
        print("="*80)

        for v in self.versions['versions']:
            current_marker = " ← CURRENT" if v['version'] == self.versions['current_version'] else ""
            print(f"\nVersion {v['version']}{current_marker}")
            print(f"  Date: {v['date']}")
            print(f"  Model: {v['model_type']}")
            print(f"  Test Accuracy: {v['test_accuracy']:.4f} ({v['test_accuracy']*100:.2f}%)")
            print(f"  Training Samples: {v['training_samples']} games")
            print(f"  Features: {v['features_used']}")
            if v['notes']:
                print(f"  Notes: {v['notes']}")

        # Show improvement over time
        if len(self.versions['versions']) > 1:
            first = self.versions['versions'][0]
            latest = self.versions['versions'][-1]
            improvement = (latest['test_accuracy'] - first['test_accuracy']) * 100

            print(f"\n{'='*80}")
            print(f"Overall Improvement: {improvement:+.2f}% (v1 → v{latest['version']})")
            print(f"  Initial: {first['test_accuracy']*100:.2f}%")
            print(f"  Current: {latest['test_accuracy']*100:.2f}%")
            print("="*80 + "\n")


def track_model_performance(train_acc, test_acc, features_used,
                           training_samples, notes=''):
    """
    Track model performance after training.
    Call this after training a new model.
    """
    manager = ModelVersionManager()
    version = manager.add_version(
        train_acc=train_acc,
        test_acc=test_acc,
        features_used=features_used,
        training_samples=training_samples,
        model_type='XGBoost',
        notes=notes
    )

    return version


if __name__ == "__main__":
    # Test - print version history
    manager = ModelVersionManager()
    manager.print_history()
