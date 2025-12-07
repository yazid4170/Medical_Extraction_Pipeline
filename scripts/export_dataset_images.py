"""Export selected documents from the ekacare dataset to disk for demos."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from pipeline.ingest import DatasetIngestor


def main() -> None:
    output_dir = Path("artifacts/dataset_samples")
    output_dir.mkdir(parents=True, exist_ok=True)
    ingestor = DatasetIngestor()
    dataset = ingestor.load()
    ingestor.materialize_to_disk(dataset, output_dir)
    print(f"Dataset samples exported to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
