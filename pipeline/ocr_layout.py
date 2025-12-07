"""OCR and rudimentary layout analysis helpers for the medical document pipeline."""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import pytesseract
from pytesseract import TesseractError, TesseractNotFoundError

logger = logging.getLogger(__name__)


@dataclass
class OCRWord:
    """Representation of a single OCR word along with its bounding box."""

    text: str
    confidence: float
    bbox: Dict[str, int]


@dataclass
class OCRResult:
    """Aggregate OCR output including raw text and layout primitives."""

    full_text: str
    words: List[OCRWord]
    tables: List[Dict]


class OCRLayoutEngine:
    """Wraps pytesseract to deliver OCR text plus a lightweight layout structure."""

    def __init__(self, language: str = "eng+hin", tesseract_cmd: Optional[str] = None) -> None:
        # Store language configuration; include Hindi by default for multilingual robustness.
        self.language = language
        self._configure_tesseract(tesseract_cmd)

    def _configure_tesseract(self, tesseract_cmd: Optional[str]) -> None:
        """Set pytesseract command path when available."""

        configured = False
        candidate = tesseract_cmd or os.getenv("TESSERACT_CMD")
        if candidate and Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            configured = True
        if not configured and os.name == "nt":
            default_paths = [
                Path(r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"),
                Path(r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe"),
            ]
            for default in default_paths:
                if default.exists():
                    pytesseract.pytesseract.tesseract_cmd = str(default)
                    configured = True
                    break
        if not configured:
            logger.debug("Tesseract command path not set; relying on system PATH")

    def _load_image(self, payload: bytes) -> Image.Image:
        """Decode raw bytes into a Pillow image object."""

        try:
            return Image.open(io.BytesIO(payload)).convert("RGB")
        except Exception as exc:  # pragma: no cover - defensive branch
            logger.error("Failed to decode image payload: %s", exc)
            raise

    def run_ocr(self, image_bytes: bytes) -> OCRResult:
        """Execute OCR on a single page and return structured results."""

        image = self._load_image(image_bytes)
        logger.debug("Running pytesseract OCR")
        # Request detailed TSV data so we can reconstruct layout features.
        tsv_data = pytesseract.image_to_data(image, lang=self.language, output_type=pytesseract.Output.DICT)
        words: List[OCRWord] = []
        collected_lines: List[str] = []
        for idx in range(len(tsv_data["text"])):
            text = tsv_data["text"][idx].strip()
            if not text:
                continue
            confidence = float(tsv_data.get("conf", [0])[idx]) / 100.0
            bbox = {
                "left": int(tsv_data["left"][idx]),
                "top": int(tsv_data["top"][idx]),
                "width": int(tsv_data["width"][idx]),
                "height": int(tsv_data["height"][idx]),
            }
            words.append(OCRWord(text=text, confidence=confidence, bbox=bbox))
            collected_lines.append(text)
        full_text = " ".join(collected_lines)
        tables = self._detect_tables(words)
        return OCRResult(full_text=full_text, words=words, tables=tables)

    def _detect_tables(self, words: List[OCRWord]) -> List[Dict]:
        """Detect table-like clusters by grouping words with similar vertical alignment."""

        if not words:
            return []
        y_positions = np.array([word.bbox["top"] for word in words])
        median_spacing = np.median(np.diff(np.sort(y_positions))) if len(y_positions) > 1 else 0
        threshold = max(10, median_spacing * 1.5)
        clusters: Dict[int, List[OCRWord]] = {}
        for word in words:
            assigned_key: Optional[int] = None
            for key in clusters:
                if abs(clusters[key][0].bbox["top"] - word.bbox["top"]) <= threshold:
                    assigned_key = key
                    break
            if assigned_key is None:
                assigned_key = len(clusters)
                clusters[assigned_key] = []
            clusters[assigned_key].append(word)
        tables: List[Dict] = []
        for cluster_words in clusters.values():
            if len(cluster_words) < 5:
                continue
            # Build a simple representation with concatenated text and bounding rectangle.
            left = min(w.bbox["left"] for w in cluster_words)
            top = min(w.bbox["top"] for w in cluster_words)
            right = max(w.bbox["left"] + w.bbox["width"] for w in cluster_words)
            bottom = max(w.bbox["top"] + w.bbox["height"] for w in cluster_words)
            tables.append(
                {
                    "text": " ".join(w.text for w in cluster_words),
                    "bbox": {"left": left, "top": top, "width": right - left, "height": bottom - top},
                }
            )
        return tables

    def classify_document_type(self, ocr_text: str) -> str:
        """Heuristic classifier that maps documents to coarse types."""

        text_lower = ocr_text.lower()
        if any(keyword in text_lower for keyword in ["hemoglobin", "test", "reference", "range"]):
            return "lab_report"
        if any(keyword in text_lower for keyword in ["tablet", "capsule", "take", "dosage"]):
            return "prescription"
        if any(keyword in text_lower for keyword in ["ultrasound", "gestation", "follicle"]):
            return "ultrasound"
        return "mixed"

    def run(self, image_bytes_list: List[bytes]) -> OCRResult:
        """Process a multi-page document and merge OCR results."""

        aggregated_text: List[str] = []
        aggregated_words: List[OCRWord] = []
        aggregated_tables: List[Dict] = []
        for page_index, image_bytes in enumerate(image_bytes_list):
            logger.info("Running OCR for page %d", page_index)
            result = self.run_ocr(image_bytes)
            aggregated_text.append(result.full_text)
            aggregated_words.extend(result.words)
            aggregated_tables.extend(result.tables)
        merged_result = OCRResult(
            full_text="\n".join(aggregated_text),
            words=aggregated_words,
            tables=aggregated_tables,
        )
        return merged_result

    def run_with_fallback(self, image_bytes_list: List[bytes]) -> OCRResult:
        """Run OCR but fall back to a dummy result when Tesseract fails."""

        try:
            return self.run(image_bytes_list)
        except (TesseractError, TesseractNotFoundError, OSError) as exc:
            logger.error("Tesseract unavailable or failed: %s", exc)
            return OCRResult(full_text="", words=[], tables=[])
