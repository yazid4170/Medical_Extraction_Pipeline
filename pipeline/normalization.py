"""Entity normalization and unit conversion routines for structured medical data."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover - optional dependency guard
    fuzz = None
    process = None

logger = logging.getLogger(__name__)


@dataclass
class OntologyEntry:
    """Canonical representation for an ontology item."""

    canonical_name: str
    code: Optional[str]
    aliases: List[str]


class OntologyCatalog:
    """Utility helper that loads ontology dictionaries from JSON files."""

    def __init__(self, path: Path) -> None:
        # Read the JSON structure and inflate it into ontology entries.
        with path.open("r", encoding="utf-8") as fp:
            raw = json.load(fp)
        self.entries: List[OntologyEntry] = []
        for item in raw:
            self.entries.append(
                OntologyEntry(
                    canonical_name=item.get("canonical_name"),
                    code=item.get("code"),
                    aliases=item.get("aliases", []),
                )
            )
        # Build a lookup for direct matches to avoid repeated scans.
        self.direct_map: Dict[str, OntologyEntry] = {
            entry.canonical_name.lower(): entry for entry in self.entries if entry.canonical_name
        }

    def match(self, query: str) -> Optional[OntologyEntry]:
        """Return the best ontology match for the given query string."""

        if not query:
            return None
        normalized_query = query.lower().strip()
        if normalized_query in self.direct_map:
            return self.direct_map[normalized_query]
        # Try alias lookup before fuzzy matching for speed.
        for entry in self.entries:
            if normalized_query in (alias.lower() for alias in entry.aliases):
                return entry
        # Fall back to fuzzy matching when the optional dependency is available.
        if process:
            choices = {entry.canonical_name: entry for entry in self.entries}
            match = process.extractOne(normalized_query, choices.keys(), scorer=fuzz.token_sort_ratio)
            if match and match[1] >= 75:
                return choices[match[0]]
        return None


class NormalizationEngine:
    """Applies ontology normalization and value standardization to predictions."""

    def __init__(self, ontology_dir: Path) -> None:
        # Preload ontologies so downstream calls are lightweight.
        self.lab_catalog = OntologyCatalog(ontology_dir / "lab_tests.json")
        self.diagnosis_catalog = OntologyCatalog(ontology_dir / "diagnoses.json")
        self.drug_catalog = OntologyCatalog(ontology_dir / "drugs.json")

    def normalize_document(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize all entities present in the prediction payload."""

        normalized = json.loads(json.dumps(prediction))
        normalized["lab_tests"] = [self._normalize_lab_test(test) for test in prediction.get("lab_tests", [])]
        normalized["diagnoses"] = [self._normalize_diagnosis(diag) for diag in prediction.get("diagnoses", [])]
        normalized["medications"] = [self._normalize_medication(med) for med in prediction.get("medications", [])]
        return normalized

    def _normalize_lab_test(self, test: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Normalize lab test names and apply unit conversions when relevant."""

        name_value = (test.get("name") or {}).get("value")
        entry = self.lab_catalog.match(name_value or "")
        canonical_name = entry.canonical_name if entry else name_value
        code = entry.code if entry else None
        raw_value = (test.get("value") or {}).get("value")
        raw_unit = (test.get("unit") or {}).get("value")
        canonical_value, canonical_unit = self._convert_units(canonical_name, raw_value, raw_unit)
        return {
            "raw": test,
            "canonical_name": canonical_name,
            "code": code,
            "canonical_value": canonical_value,
            "canonical_unit": canonical_unit,
        }

    def _convert_units(self, name: Optional[str], value: Optional[str], unit: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """Convert selected fertility markers into canonical units."""

        if not name or not value:
            return None, unit
        try:
            numeric_value = float(str(value).split()[0])
        except ValueError:
            return None, unit
        name_lower = name.lower()
        if "amh" in name_lower:
            if unit and unit.lower() in {"pmol/l", "pmol per l"}:
                converted = numeric_value / 7.14
                return round(converted, 3), "ng/mL"
            return numeric_value, unit or "ng/mL"
        if name_lower in {"fsh", "lh", "estradiol", "progesterone", "prolactin"}:
            return numeric_value, unit or "mIU/mL"
        if "glucose" in name_lower and unit and unit.lower() == "mmol/l":
            converted = numeric_value * 18.0182
            return round(converted, 2), "mg/dL"
        if "hba1c" in name_lower:
            return numeric_value, unit or "%"
        return numeric_value, unit

    def _normalize_diagnosis(self, diag: Dict[str, Any]) -> Dict[str, Any]:
        """Match diagnoses to SNOMED concepts."""

        name = (diag.get("name") or {}).get("value") if isinstance(diag.get("name"), dict) else diag.get("name")
        entry = self.diagnosis_catalog.match(name or "")
        return {
            "raw": diag,
            "canonical_name": entry.canonical_name if entry else name,
            "code": entry.code if entry else None,
        }

    def _normalize_medication(self, med: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize drug names to RxNorm or generic equivalents."""

        name_value = (med.get("name") or {}).get("value") if isinstance(med.get("name"), dict) else med.get("name")
        entry = self.drug_catalog.match(name_value or "")
        return {
            "raw": med,
            "generic_name": entry.canonical_name if entry else name_value,
            "rxnorm_code": entry.code if entry else None,
        }
