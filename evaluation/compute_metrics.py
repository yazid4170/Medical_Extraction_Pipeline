"""Evaluation script computing metrics for the multimodal medical pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from jiwer import wer

from pipeline.ingest import DatasetIngestor, MedicalDocument
from pipeline.ocr_layout import OCRLayoutEngine
from pipeline.extraction_vlm import (
    DocumentExtractionPipeline,
    DummyVLMClient,
    MiniCPMVClient,
    MiniCPMGGUFClient,
    VLMClient,
)
from pipeline.normalization import NormalizationEngine

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class DocumentMetrics:
    """Container for per-document evaluation results."""

    doc_id: str
    doc_type: str
    entity_precision: float
    entity_recall: float
    entity_f1: float
    relation_f1: float
    ocr_wer: Optional[float]
    fertility_notes: str
    errors: str


class MetricsComputer:
    """Compute metrics by aligning predictions with ground truth annotations."""

    def __init__(
        self,
        ontology_dir: Path,
        output_dir: Path,
        vlm_backend: str = "dummy",
        minicpm_model_id: Optional[str] = None,
        minicpm_device: Optional[str] = None,
        minicpm_gguf_path: Optional[Path] = None,
        minicpm_gguf_mmproj: Optional[Path] = None,
        minicpm_gguf_gpu_layers: int = 0,
        minicpm_gguf_ctx: int = 4096,
        minicpm_gguf_max_new_tokens: int = 512,
        minicpm_gguf_temperature: float = 0.0,
    ) -> None:
        # Prepare normalization engine and ensure output directory exists.
        self.normalizer = NormalizationEngine(ontology_dir)
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.vlm_backend = vlm_backend
        self.minicpm_model_id = minicpm_model_id
        self.minicpm_device = minicpm_device
        self.minicpm_gguf_path = minicpm_gguf_path
        self.minicpm_gguf_mmproj = minicpm_gguf_mmproj
        self.minicpm_gguf_gpu_layers = minicpm_gguf_gpu_layers
        self.minicpm_gguf_ctx = minicpm_gguf_ctx
        self.minicpm_gguf_max_new_tokens = minicpm_gguf_max_new_tokens
        self.minicpm_gguf_temperature = minicpm_gguf_temperature

    def run_pipeline(self, document: MedicalDocument) -> Dict[str, Any]:
        """Execute OCR, VLM extraction, and normalization for a single document."""

        ocr_engine = OCRLayoutEngine()
        vlm_pipeline = DocumentExtractionPipeline(self._build_vlm_client())
        ocr_result = ocr_engine.run_with_fallback(document.images)
        raw_predictions = vlm_pipeline.run(document.images, ocr_result)
        raw_predictions["ocr_text"] = ocr_result.full_text
        normalized = self.normalizer.normalize_document(raw_predictions)
        return {
            "raw": raw_predictions,
            "normalized": normalized,
            "ocr": ocr_result,
        }

    def _build_vlm_client(self) -> VLMClient:
        if self.vlm_backend == "minicpmv":
            model_id = self.minicpm_model_id or "openbmb/MiniCPM-V-2_6-int4"
            logger.info("Using MiniCPM-V backend with model %s", model_id)
            return MiniCPMVClient(model_id=model_id, device=self.minicpm_device)
        if self.vlm_backend == "minicpmv_gguf":
            if not self.minicpm_gguf_path:
                raise ValueError("--minicpm-gguf-path must be provided when using the minicpmv_gguf backend")
            logger.info("Using MiniCPM GGUF backend with checkpoint %s", self.minicpm_gguf_path)
            return MiniCPMGGUFClient(
                model_path=str(self.minicpm_gguf_path),
                mmproj_path=str(self.minicpm_gguf_mmproj) if self.minicpm_gguf_mmproj else None,
                max_new_tokens=self.minicpm_gguf_max_new_tokens,
                temperature=self.minicpm_gguf_temperature,
                n_ctx=self.minicpm_gguf_ctx,
                gpu_layers=self.minicpm_gguf_gpu_layers,
            )
        if self.vlm_backend != "dummy":
            logger.warning("Unknown VLM backend '%s'; falling back to dummy", self.vlm_backend)
        return DummyVLMClient()

    def compute_metrics(self, prediction: Dict[str, Any], ground_truth: Dict[str, Any]) -> DocumentMetrics:
        """Compute entity, relation, and OCR scores for a document."""

        pred_entities = self._collect_entity_set(prediction)
        gt_entities = self._collect_entity_set(ground_truth)
        precision, recall, f1 = self._compute_prf(pred_entities, gt_entities)
        relation_f1 = self._compute_relation_f1(prediction, ground_truth)
        ocr_score = self._compute_ocr_wer(prediction, ground_truth)
        fertility_notes = self._compose_fertility_notes(prediction)
        errors = self._diagnose_errors(pred_entities, gt_entities)
        doc_type = prediction.get("metadata", {}).get("document_type", {}).get("value") if isinstance(prediction.get("metadata"), dict) else "unknown"
        return DocumentMetrics(
            doc_id=prediction.get("doc_id", "unknown"),
            doc_type=doc_type or "unknown",
            entity_precision=precision,
            entity_recall=recall,
            entity_f1=f1,
            relation_f1=relation_f1,
            ocr_wer=ocr_score,
            fertility_notes=fertility_notes,
            errors=errors,
        )

    def _collect_entity_set(self, payload: Dict[str, Any]) -> List[Tuple[str, str]]:
        """Flatten entities into a comparable set of tuples."""

        entities: List[Tuple[str, str]] = []
        patient = payload.get("patient", {})
        if isinstance(patient, dict):
            for field, value in patient.items():
                field_value = value.get("value") if isinstance(value, dict) else value
                if field_value:
                    entities.append((f"patient_{field}", str(field_value).lower()))
        for test in payload.get("lab_tests", []):
            name = test.get("name", {}).get("value") if isinstance(test.get("name"), dict) else test.get("name")
            value = test.get("value", {}).get("value") if isinstance(test.get("value"), dict) else test.get("value")
            if name:
                entities.append(("lab", f"{name.lower()}::{value}"))
        for diag in payload.get("diagnoses", []):
            name = diag.get("name", {}).get("value") if isinstance(diag.get("name"), dict) else diag.get("name")
            if name:
                entities.append(("diagnosis", name.lower()))
        for med in payload.get("medications", []):
            name = med.get("name", {}).get("value") if isinstance(med.get("name"), dict) else med.get("name")
            if name:
                entities.append(("medication", name.lower()))
        return entities

    def _compute_prf(self, pred: Iterable[Tuple[str, str]], truth: Iterable[Tuple[str, str]]) -> Tuple[float, float, float]:
        """Compute precision/recall/F1 from entity tuples."""

        pred_set = set(pred)
        truth_set = set(truth)
        true_positive = len(pred_set & truth_set)
        precision = true_positive / len(pred_set) if pred_set else 0.0
        recall = true_positive / len(truth_set) if truth_set else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        return precision, recall, f1

    def _compute_relation_f1(self, prediction: Dict[str, Any], ground_truth: Dict[str, Any]) -> float:
        """Compute relation-level F1 using encounter-level triples."""

        pred_triples = set(self._build_triples(prediction))
        gt_triples = set(self._build_triples(ground_truth))
        true_positive = len(pred_triples & gt_triples)
        precision = true_positive / len(pred_triples) if pred_triples else 0.0
        recall = true_positive / len(gt_triples) if gt_triples else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _build_triples(self, payload: Dict[str, Any]) -> List[Tuple[str, str, str]]:
        """Create triples in the format (encounter, predicate, object)."""

        encounter_id = payload.get("doc_id", "encounter")
        triples: List[Tuple[str, str, str]] = []
        for test in payload.get("lab_tests", []):
            name = test.get("name", {}).get("value") if isinstance(test.get("name"), dict) else test.get("name")
            if name:
                triples.append((encounter_id, "HAS_TEST", name.lower()))
        for diag in payload.get("diagnoses", []):
            name = diag.get("name", {}).get("value") if isinstance(diag.get("name"), dict) else diag.get("name")
            if name:
                triples.append((encounter_id, "HAS_DIAGNOSIS", name.lower()))
        for med in payload.get("medications", []):
            name = med.get("name", {}).get("value") if isinstance(med.get("name"), dict) else med.get("name")
            if name:
                triples.append((encounter_id, "PRESCRIBED", name.lower()))
        return triples

    def _compute_ocr_wer(self, prediction: Dict[str, Any], ground_truth: Dict[str, Any]) -> Optional[float]:
        """Compute word error rate between OCR output and ground truth text when available."""

        predicted_text = prediction.get("ocr_text") or prediction.get("ocr", {}).get("full_text") if isinstance(prediction.get("ocr"), dict) else None
        ground_truth_text = ground_truth.get("full_text") or ground_truth.get("ocr_text")
        if not predicted_text or not ground_truth_text:
            return None
        return wer(ground_truth_text, predicted_text)

    def _compose_fertility_notes(self, prediction: Dict[str, Any]) -> str:
        """Generate a short textual summary of fertility-relevant findings."""

        notes: List[str] = []
        for test in prediction.get("lab_tests", []):
            name = test.get("name", {}).get("value") if isinstance(test.get("name"), dict) else test.get("name")
            value = test.get("value", {}).get("value") if isinstance(test.get("value"), dict) else test.get("value")
            if name and name.upper() in {"AMH", "FSH", "LH", "E2", "ESTRADIOL", "PROGESTERONE"}:
                notes.append(f"{name}={value}")
        for diag in prediction.get("diagnoses", []):
            name = diag.get("name", {}).get("value") if isinstance(diag.get("name"), dict) else diag.get("name")
            if name:
                notes.append(name)
        for med in prediction.get("medications", []):
            name = med.get("name", {}).get("value") if isinstance(med.get("name"), dict) else med.get("name")
            dosage = med.get("dosage", {}).get("value") if isinstance(med.get("dosage"), dict) else med.get("dosage")
            if name:
                notes.append(f"{name} {dosage}" if dosage else name)
        return "; ".join(notes)

    def _diagnose_errors(self, pred_entities: Iterable[Tuple[str, str]], gt_entities: Iterable[Tuple[str, str]]) -> str:
        """Provide a lightweight textual description of mismatched entities."""

        pred_set = set(pred_entities)
        gt_set = set(gt_entities)
        missing = gt_set - pred_set
        extra = pred_set - gt_set
        parts: List[str] = []
        if missing:
            parts.append(f"Missing {len(missing)} entities")
        if extra:
            parts.append(f"Extra {len(extra)} entities")
        return ", ".join(parts) or ""

    def write_summary(self, metrics: List[DocumentMetrics], output_path: Path) -> None:
        """Persist metrics to CSV and print aggregate statistics."""

        with output_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                "Document ID",
                "Type",
                "Entity Precision",
                "Entity Recall",
                "Entity F1",
                "Relation F1",
                "OCR WER",
                "Fertility Notes",
                "Errors",
            ])
            for metric in metrics:
                writer.writerow([
                    metric.doc_id,
                    metric.doc_type,
                    f"{metric.entity_precision:.3f}",
                    f"{metric.entity_recall:.3f}",
                    f"{metric.entity_f1:.3f}",
                    f"{metric.relation_f1:.3f}",
                    "" if metric.ocr_wer is None else f"{metric.ocr_wer:.3f}",
                    metric.fertility_notes,
                    metric.errors,
                ])
        self._print_aggregates(metrics)

    def _print_aggregates(self, metrics: List[DocumentMetrics]) -> None:
        """Compute macro averages and print them."""

        if not metrics:
            logger.warning("No metrics to aggregate")
            return
        precision = sum(m.entity_precision for m in metrics) / len(metrics)
        recall = sum(m.entity_recall for m in metrics) / len(metrics)
        f1 = sum(m.entity_f1 for m in metrics) / len(metrics)
        relation = sum(m.relation_f1 for m in metrics) / len(metrics)
        logger.info("Macro Entity Precision: %.3f", precision)
        logger.info("Macro Entity Recall: %.3f", recall)
        logger.info("Macro Entity F1: %.3f", f1)
        logger.info("Macro Relation F1: %.3f", relation)


def main() -> None:
    """CLI entry point parsing arguments and orchestrating metric computation."""

    parser = argparse.ArgumentParser(description="Compute metrics for the medical extraction pipeline")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory to store predictions and metrics")
    parser.add_argument("--ontology-dir", type=Path, default=Path("ontologies"), help="Directory containing ontology JSON files")
    parser.add_argument("--run-pipeline", action="store_true", help="Run the full pipeline before computing metrics")
    parser.add_argument(
        "--vlm-backend",
        choices=["dummy", "minicpmv", "minicpmv_gguf"],
        default="dummy",
        help="Choose the vision-language backend to use for extraction",
    )
    parser.add_argument(
        "--minicpm-model-id",
        default=None,
        help="Optional override for the MiniCPM model identifier",
    )
    parser.add_argument(
        "--minicpm-device",
        default=None,
        help="Explicit device string for MiniCPM (e.g., 'cuda', 'cuda:0', 'cpu')",
    )
    parser.add_argument(
        "--minicpm-gguf-path",
        type=Path,
        default=None,
        help="Path to the MiniCPM GGUF checkpoint when using the minicpmv_gguf backend",
    )
    parser.add_argument(
        "--minicpm-gguf-mmproj",
        type=Path,
        default=None,
        help="Optional path to the mmproj file paired with the GGUF checkpoint",
    )
    parser.add_argument(
        "--minicpm-gguf-gpu-layers",
        type=int,
        default=0,
        help="Number of layers to offload to GPU when running llama.cpp (set >0 if GPU is available)",
    )
    parser.add_argument(
        "--minicpm-gguf-ctx",
        type=int,
        default=4096,
        help="Context window for the llama.cpp MiniCPM runner",
    )
    parser.add_argument(
        "--minicpm-gguf-max-new-tokens",
        type=int,
        default=512,
        help="Maximum new tokens to sample with the GGUF backend",
    )
    parser.add_argument(
        "--minicpm-gguf-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for the GGUF backend",
    )
    args = parser.parse_args()

    computer = MetricsComputer(
        args.ontology_dir,
        args.output_dir,
        vlm_backend=args.vlm_backend,
        minicpm_model_id=args.minicpm_model_id,
        minicpm_device=args.minicpm_device,
        minicpm_gguf_path=args.minicpm_gguf_path,
        minicpm_gguf_mmproj=args.minicpm_gguf_mmproj,
        minicpm_gguf_gpu_layers=args.minicpm_gguf_gpu_layers,
        minicpm_gguf_ctx=args.minicpm_gguf_ctx,
        minicpm_gguf_max_new_tokens=args.minicpm_gguf_max_new_tokens,
        minicpm_gguf_temperature=args.minicpm_gguf_temperature,
    )
    metrics: List[DocumentMetrics] = []
    if args.run_pipeline:
        ingestor = DatasetIngestor()
        dataset = ingestor.load()
        predictions_dir = args.output_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        for document in ingestor.iter_documents(dataset):
            logger.info("Evaluating document %s", document.doc_id)
            result = computer.run_pipeline(document)
            prediction_payload = result["raw"]
            prediction_payload["doc_id"] = document.doc_id
            prediction_path = predictions_dir / f"{document.doc_id}.json"
            with prediction_path.open("w", encoding="utf-8") as fp:
                json.dump(prediction_payload, fp, indent=2, ensure_ascii=False)
            metrics.append(
                computer.compute_metrics(
                    prediction=prediction_payload,
                    ground_truth=document.ground_truth or {},
                )
            )
    else:
        predictions_dir = args.output_dir / "predictions"
        if not predictions_dir.exists():
            raise ValueError("Predictions directory does not exist; run with --run-pipeline first or provide predictions.")
        for prediction_file in predictions_dir.glob("*.json"):
            with prediction_file.open("r", encoding="utf-8") as fp:
                prediction_payload = json.load(fp)
            ground_truth_path = prediction_file.with_name(prediction_file.stem + "_ground_truth.json")
            ground_truth = {}
            if ground_truth_path.exists():
                with ground_truth_path.open("r", encoding="utf-8") as fp:
                    ground_truth = json.load(fp)
            metrics.append(computer.compute_metrics(prediction_payload, ground_truth))
    summary_path = args.output_dir / "metrics.csv"
    computer.write_summary(metrics, summary_path)


if __name__ == "__main__":
    main()
