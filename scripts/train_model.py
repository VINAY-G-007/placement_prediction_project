from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from predictor.ml import train_from_csv  # noqa: E402

# Change this to your CSV file name in /data
DATASET_NAME = "placement.csv"
TARGET_COLUMN = "status"  # change to "placed" if your dataset uses that column

if __name__ == "__main__":
    csv_path = BASE_DIR / "data" / DATASET_NAME
    metadata = train_from_csv(csv_path, target_column=TARGET_COLUMN)
    print("\nTraining complete.")
    print(f"Best model: {metadata['best_model_name']}")
    print(f"Best accuracy: {metadata['best_accuracy']:.4f}")
    print(f"Artifacts saved in: {BASE_DIR / 'artifacts'}")
