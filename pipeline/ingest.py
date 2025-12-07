"""Utilities for loading the ekacare medical records dataset and representing documents."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable, List, Optional, Union

from PIL import Image

from datasets import DatasetDict, load_dataset

logger = logging.getLogger(__name__)


@dataclass
class MedicalDocument:
    """Lightweight container for a single medical record sample."""

    doc_id: str
    images: List[bytes]
    ground_truth: dict
    split: Optional[str] = None


class DatasetIngestor:
    """Component responsible for downloading and caching the Hugging Face dataset."""

    def __init__(self, dataset_name: str = "ekacare/medical_records_parsing_validation_set") -> None:
        # Store the dataset identifier so the caller can override it during testing.
        self.dataset_name = dataset_name

    def load(self, cache_dir: Optional[Path] = None) -> DatasetDict:
        """Load the dataset, leveraging an optional cache directory."""

        logger.info("Loading dataset %s", self.dataset_name)
        # Use Hugging Face datasets to fetch the remote bundle with optional caching.
        dataset_kwargs = {}
        if cache_dir:
            dataset_kwargs["cache_dir"] = str(cache_dir)
        token = os.getenv("HF_HUB_TOKEN") or os.getenv("HF_TOKEN")
        if token:
            dataset_kwargs["token"] = token
        else:
            dataset_kwargs["token"] = True
        dataset = load_dataset(self.dataset_name, **dataset_kwargs)
        logger.info("Loaded splits: %s", list(dataset.keys()))
        return dataset

    def iter_documents(self, dataset: DatasetDict) -> Iterable[MedicalDocument]:
        """Yield `MedicalDocument` objects for every split and row."""

        for split_name, split in dataset.items():
            logger.debug("Processing split %s with %d rows", split_name, len(split))
            for row_index, row in enumerate(split):
                # Build a predictable identifier leveraging the row's existing id when present.
                raw_doc_id = row.get("doc_id") or row.get("document_id") or row.get("id")
                if raw_doc_id is None or str(raw_doc_id).lower() == "none":
                    logger.warning("Missing document identifier; generating synthetic one")
                    doc_id = f"{split_name}_{row_index:04d}"
                else:
                    doc_id = str(raw_doc_id)

                # Gather image-like payloads; dataset rows can include multiple pages.
                images: List[bytes] = []
                image_entries = row.get("images") or row.get("image") or row.get("image_bytes") or []
                if isinstance(image_entries, (list, tuple)):
                    for img in image_entries:
                        converted = self._ensure_bytes(img)
                        if converted:
                            images.append(converted)
                        else:
                            logger.debug("Skipping unsupported image type for doc %s", doc_id)
                elif image_entries:
                    single_image = image_entries
                    converted = self._ensure_bytes(single_image)
                    if converted:
                        images.append(converted)

                # Parse the ground truth JSON if it is stored as a string.
                ground_truth_raw = row.get("ground_truth") or row.get("annotations") or {}
                if isinstance(ground_truth_raw, str):
                    try:
                        ground_truth = json.loads(ground_truth_raw)
                    except json.JSONDecodeError as exc:
                        logger.error("Failed to parse ground truth for %s: %s", doc_id, exc)
                        ground_truth = {}
                else:
                    ground_truth = ground_truth_raw

                yield MedicalDocument(
                    doc_id=doc_id,
                    images=images,
                    ground_truth=ground_truth,
                    split=split_name,
                )

    def _ensure_bytes(self, asset: Union[bytes, Image.Image, dict, None]) -> Optional[bytes]:
        """Convert various asset formats into raw image bytes."""

        if asset is None:
            return None
        if isinstance(asset, bytes):
            return asset
        if isinstance(asset, Image.Image):
            buffer = BytesIO()
            asset.save(buffer, format="PNG")
            return buffer.getvalue()
        if isinstance(asset, dict):
            if "bytes" in asset and isinstance(asset["bytes"], (bytes, bytearray)):
                return bytes(asset["bytes"])
            if "path" in asset:
                try:
                    return Path(asset["path"]).read_bytes()
                except OSError:
                    logger.debug("Unable to read image path %s", asset["path"])
        return None

    def materialize_to_disk(self, dataset: DatasetDict, output_dir: Path) -> None:
        """Persist dataset assets to disk for offline experimentation."""

        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Materializing dataset to %s", output_dir)
        for document in self.iter_documents(dataset):
            doc_dir = output_dir / document.doc_id
            doc_dir.mkdir(exist_ok=True)
            # Write ground truth for easier inspection.
            ground_truth_path = doc_dir / "ground_truth.json"
            with ground_truth_path.open("w", encoding="utf-8") as fp:
                json.dump(document.ground_truth, fp, indent=2, ensure_ascii=False)
            # Store metadata so downstream tools know the split.
            meta_path = doc_dir / "metadata.json"
            with meta_path.open("w", encoding="utf-8") as fp:
                json.dump({"split": document.split}, fp, indent=2)
            for page_index, image_bytes in enumerate(document.images):
                if not image_bytes:
                    continue
                try:
                    image = Image.open(BytesIO(image_bytes))
                    image.save(doc_dir / f"page_{page_index:02d}.png", format="PNG")
                except Exception as exc:  # pragma: no cover - defensive path
                    logger.debug("Skipping image for %s (page %d): %s", document.doc_id, page_index, exc)
