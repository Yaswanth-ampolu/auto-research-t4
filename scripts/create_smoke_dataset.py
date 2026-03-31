"""
Create a tiny local train/validation parquet dataset for smoke testing.

This avoids any network dependency and gives prepare.py enough data to train
the tokenizer and build the dataloaders.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from prepare import DATA_DIR, TRAIN_FILENAMES, VAL_FILENAME

TRAIN_FILENAME = TRAIN_FILENAMES[0]

TRAIN_TEXTS = [
    "The cat sat on the warm window and watched the rain.",
    "A small robot learned to sort bright blocks by color.",
    "The child packed apples, pencils, and a red notebook.",
    "Tiny stories are useful for quick model experiments.",
    "A fox walked softly through the quiet green field at dawn.",
    "The baker mixed flour, water, and salt in a silver bowl.",
    "Three birds landed near the pond and drank clear water.",
    "A blue train rolled past farms, trees, and little houses.",
    "The teacher wrote a short sentence on the white board.",
    "Night came slowly and the stars appeared above the hill.",
    "The puppy chased a leaf and then fell asleep on a rug.",
    "A bright kite moved across the sky in the spring wind.",
] * 8

VAL_TEXTS = [
    "The moon shone over the garden while everyone slept.",
    "A small boat crossed the lake before sunrise.",
    "The girl counted shells and lined them up by size.",
    "Morning light filled the room and warmed the wooden floor.",
    "A careful student copied each word into the notebook.",
    "The rabbit listened, waited, and hopped into the grass.",
] * 4

def write_shard(path: Path, texts: list[str]) -> None:
    table = pa.table({"text": texts})
    pq.write_table(table, path)

def main() -> None:
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / TRAIN_FILENAME
    val_path = data_dir / VAL_FILENAME

    write_shard(train_path, TRAIN_TEXTS)
    write_shard(val_path, VAL_TEXTS)

    print(f"Wrote smoke train shard: {train_path}")
    print(f"Wrote smoke val shard:   {val_path}")
    print(f"Train docs: {len(TRAIN_TEXTS)}")
    print(f"Val docs:   {len(VAL_TEXTS)}")

if __name__ == "__main__":
    main()
