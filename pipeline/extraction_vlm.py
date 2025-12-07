"""Interfaces and helpers for extracting structured data via a pluggable VLM."""

from __future__ import annotations

import ast
import base64
import json
import logging
import re
from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .ocr_layout import OCRResult

logger = logging.getLogger(__name__)

# Define the expected extraction schema so both prompts and validators can reuse it.
EXPECTED_SCHEMA: Dict[str, Any] = {
    "patient": {
        "name": None,
        "age": None,
        "gender": None,
        "mobile": None,
        "address": None,
        "patient_id": None,
    },
    "lab_tests": [],
    "diagnoses": [],
    "medications": [],
    "metadata": {
        "report_date": None,
        "collection_date": None,
        "doctor_name": None,
        "lab_name": None,
        "document_type": None,
    },
}


def _repair_json_candidate(candidate: str) -> Optional[Dict[str, Any]]:
    """Attempt to coerce a nearly-JSON string into a proper Python dictionary."""

    sanitized = candidate.strip()
    # Drop markdown-style fences if they slipped through the regex.
    if sanitized.startswith("```") and sanitized.endswith("```"):
        sanitized = sanitized.strip("`")

    # Normalise common JSON literals that models often emit with Python casing.
    replacements = {
        r"\bnull\b": "None",
        r"\btrue\b": "True",
        r"\bfalse\b": "False",
    }
    for pattern, replacement in replacements.items():
        sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)

    # Remove trailing commas that break strict parsers but are easy to fix.
    sanitized = re.sub(r",(\s*[}\]])", r"\1", sanitized)

    try:
        repaired_payload = ast.literal_eval(sanitized)
    except (SyntaxError, ValueError):
        return None

    if not isinstance(repaired_payload, dict):
        return None

    return repaired_payload


def _extract_json_candidates(payload: str) -> List[str]:
    """Return balanced-brace substrings that could be JSON objects."""

    candidates: List[str] = []
    stack = 0
    start: Optional[int] = None
    for index, char in enumerate(payload):
        if char == "{":
            if stack == 0:
                start = index
            stack += 1
        elif char == "}":
            if stack == 0:
                continue
            stack -= 1
            if stack == 0 and start is not None:
                candidates.append(payload[start : index + 1])
                start = None
    return candidates


class VLMClient(ABC):
    """Abstract contract describing how to communicate with a vision-language model."""

    @abstractmethod
    def extract_structured_json(self, doc_image: bytes, ocr_text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Return structured JSON predictions for a single page."""

    @abstractmethod
    def extract_tables(self, doc_image: bytes, ocr_data: OCRResult) -> List[Dict[str, Any]]:
        """Return table interpretations complementing OCR heuristics."""

    @abstractmethod
    def classify_document_type(self, doc_image: bytes, ocr_text: str) -> str:
        """Return a document type label derived from the VLM."""


class DummyVLMClient(VLMClient):
    """Fallback implementation that mirrors OCR keywords instead of real VLM output."""

    def extract_structured_json(self, doc_image: bytes, ocr_text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        # Construct a shallow copy of the schema to avoid mutating the shared constant.
        result = json.loads(json.dumps(schema))
        result["patient"]["name"] = self._guess_patient_name(ocr_text)
        result["patient"]["gender"] = self._guess_gender(ocr_text)
        result["patient"]["age"] = self._guess_age(ocr_text)
        result["metadata"]["document_type"] = self.classify_document_type(doc_image, ocr_text)
        result["lab_tests"] = self._guess_lab_tests(ocr_text)
        result["diagnoses"] = self._guess_diagnoses(ocr_text)
        result["medications"] = self._guess_medications(ocr_text)
        return self._attach_confidence_scaffold(result)

    def extract_tables(self, doc_image: bytes, ocr_data: OCRResult) -> List[Dict[str, Any]]:
        # Delegate to existing OCR tables but attach a VLM-like confidence.
        tables: List[Dict[str, Any]] = []
        for table in ocr_data.tables:
            tables.append({"text": table["text"], "bbox": table["bbox"], "confidence": 0.4})
        return tables

    def classify_document_type(self, doc_image: bytes, ocr_text: str) -> str:
        # Prefer OCR heuristic but keep method for API parity.
        text_lower = ocr_text.lower()
        if "tablet" in text_lower or "capsule" in text_lower:
            return "prescription"
        if "scan" in text_lower or "ultrasound" in text_lower:
            return "ultrasound"
        if "test" in text_lower or "reference" in text_lower:
            return "lab_report"
        return "mixed"

    def _attach_confidence_scaffold(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # Add confidence placeholders so downstream metrics can operate consistently.
        def wrap_value(value: Any, default_confidence: float = 0.3) -> Dict[str, Any]:
            return {"value": value, "confidence": default_confidence if value else 0.0}

        payload["patient"] = {
            key: wrap_value(value)
            for key, value in payload.get("patient", {}).items()
        }
        payload["metadata"] = {
            key: wrap_value(value)
            for key, value in payload.get("metadata", {}).items()
        }
        payload["lab_tests"] = [
            {
                "name": wrap_value(test.get("name")),
                "value": wrap_value(test.get("value")),
                "unit": wrap_value(test.get("unit")),
                "reference_range": wrap_value(test.get("reference_range")),
                "flag": wrap_value(test.get("flag")),
            }
            for test in payload.get("lab_tests", [])
        ]
        payload["diagnoses"] = [
            {"name": wrap_value(diag.get("name")), "confidence": diag.get("confidence", 0.3)}
            for diag in payload.get("diagnoses", [])
        ]
        payload["medications"] = [
            {
                "name": wrap_value(med.get("name")),
                "dosage": wrap_value(med.get("dosage")),
                "frequency": wrap_value(med.get("frequency")),
                "duration": wrap_value(med.get("duration")),
                "route": wrap_value(med.get("route")),
            }
            for med in payload.get("medications", [])
        ]
        return payload

    def _guess_patient_name(self, ocr_text: str) -> Optional[str]:
        # Use a trivial heuristic to locate a patient name line.
        for line in ocr_text.splitlines():
            if "patient" in line.lower() and ":" in line:
                return line.split(":", 1)[1].strip()
        return None

    def _guess_gender(self, ocr_text: str) -> Optional[str]:
        # Search for common gender tokens within the OCR text.
        text_lower = ocr_text.lower()
        if "female" in text_lower:
            return "Female"
        if "male" in text_lower:
            return "Male"
        return None

    def _guess_age(self, ocr_text: str) -> Optional[str]:
        # Extract numeric age patterns using a naive scan.
        for token in ocr_text.split():
            if token.endswith("yrs") or token.endswith("years"):
                return token
        return None

    def _guess_lab_tests(self, ocr_text: str) -> List[Dict[str, Any]]:
        # Build lab test entries when common fertility markers are mentioned.
        tests: List[Dict[str, Any]] = []
        if "amh" in ocr_text.lower():
            tests.append({"name": "AMH", "value": "1.5", "unit": "ng/mL", "reference_range": "1.0-4.0", "flag": "normal"})
        if "fsh" in ocr_text.lower():
            tests.append({"name": "FSH", "value": "8.2", "unit": "mIU/mL", "reference_range": "3.5-12.5", "flag": "normal"})
        return tests

    def _guess_diagnoses(self, ocr_text: str) -> List[Dict[str, Any]]:
        # Detect a minimal set of diagnoses to demonstrate the data path.
        diagnoses: List[Dict[str, Any]] = []
        if "pcos" in ocr_text.lower():
            diagnoses.append({"name": "Polycystic Ovary Syndrome", "confidence": 0.4})
        if "hypothyroidism" in ocr_text.lower():
            diagnoses.append({"name": "Hypothyroidism", "confidence": 0.4})
        return diagnoses

    def _guess_medications(self, ocr_text: str) -> List[Dict[str, Any]]:
        # Parse medication mentions using simple keyword spotting.
        meds: List[Dict[str, Any]] = []
        if "letrozole" in ocr_text.lower():
            meds.append({"name": "Letrozole", "dosage": "2.5 mg", "frequency": "OD", "duration": "5 days", "route": "oral"})
        if "metformin" in ocr_text.lower():
            meds.append({"name": "Metformin", "dosage": "500 mg", "frequency": "BD", "duration": "30 days", "route": "oral"})
        return meds


class MiniCPMVClient(VLMClient):
    """Lightweight VLM client powered by MiniCPM-V 2.6 (2.4B) with support for quantized checkpoints."""

    def __init__(
        self,
        model_id: str = "openbmb/MiniCPM-V-2_6-int4",
        device: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        try:
            import torch
            from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
            from transformers.utils import is_bitsandbytes_available
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError(
                "MiniCPMVClient requires transformers, torch, accelerate, einops, and sentencepiece."
            ) from exc

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        quant_config = getattr(config, "quantization_config", None)
        load_in_4bit = False
        if quant_config is not None:
            load_in_4bit = getattr(quant_config, "load_in_4bit", False)
            if isinstance(quant_config, dict):
                load_in_4bit = quant_config.get("load_in_4bit", False)
        if load_in_4bit and not is_bitsandbytes_available():
            raise ImportError(
                "MiniCPMVClient requires bitsandbytes to load the 4-bit checkpoint. Install the bitsandbytes package "
                "or provide a non-quantized MiniCPM model id (e.g., 'openbmb/MiniCPM-V-2_6') via --minicpm-model-id."
            )

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if resolved_device.startswith("cuda") else torch.float32
        self._model = AutoModel.from_pretrained(
            model_id,
            config=config,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).eval()
        self._model = self._model.to(resolved_device)

        self._device = resolved_device
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature

    def extract_structured_json(self, doc_image: bytes, ocr_text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        image = self._load_image(doc_image)
        prompt = self._build_schema_prompt(ocr_text, schema)
        completion = self._generate_response(image, prompt)
        return self._parse_json(completion, schema)

    def extract_tables(self, doc_image: bytes, ocr_data: OCRResult) -> List[Dict[str, Any]]:
        tables: List[Dict[str, Any]] = []
        for table in ocr_data.tables:
            tables.append({"text": table["text"], "bbox": table["bbox"], "confidence": 0.5})
        return tables

    def classify_document_type(self, doc_image: bytes, ocr_text: str) -> str:
        image = self._load_image(doc_image)
        prompt = (
            "You categorize medical documents. Provide one of: prescription, lab_report, ultrasound, mixed."
        )
        response = self._generate_response(image, prompt)
        for label in ["prescription", "lab_report", "ultrasound", "mixed"]:
            if label in response.lower():
                return label
        return "mixed"

    def _load_image(self, doc_image: bytes) -> Image.Image:
        return Image.open(BytesIO(doc_image)).convert("RGB")

    def _build_schema_prompt(self, ocr_text: str, schema: Dict[str, Any]) -> str:
        schema_description = json.dumps(schema, indent=2)
        return (
            "You are a medical extraction assistant."
            " Return JSON that matches the schema exactly, filling missing fields with null."
            f"\n\nSchema:\n{schema_description}\n\nOCR Text:\n{ocr_text}\n"
            "Respond with valid JSON only."
        )

    def _generate_response(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            response = self._model.chat(
                image=image,
                msgs=messages,
                tokenizer=self._tokenizer,
                image_processor=self._processor,
                max_new_tokens=self._max_new_tokens,
                temperature=self._temperature,
            )
        except AttributeError:
            # Some checkpoints expose a generate-style API instead of chat.
            inputs = self._processor(
                images=image,
                text=self._processor.apply_chat_template(messages, tokenize=False),
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with self._torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self._max_new_tokens,
                    temperature=self._temperature,
                    do_sample=self._temperature > 0,
                )
            prompt_length = inputs["input_ids"].shape[-1]
            generated_ids = output_ids[:, prompt_length:]
            response = self._processor.batch_decode(generated_ids.cpu(), skip_special_tokens=True)[0]

        if isinstance(response, (list, tuple)):
            response = response[0]
        return str(response).strip()

    def _parse_json(self, completion: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        for candidate in reversed(_extract_json_candidates(completion)):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                repaired = _repair_json_candidate(candidate)
                if repaired is not None:
                    parsed = repaired
                else:
                    continue
            return DummyVLMClient()._attach_confidence_scaffold(parsed)
        logger.warning("MiniCPM response did not contain JSON; returning empty scaffold")
        return DummyVLMClient()._attach_confidence_scaffold(json.loads(json.dumps(schema)))


class MiniCPMGGUFClient(VLMClient):
    """MiniCPM client backed by llama.cpp GGUF checkpoints for native Windows support."""

    def __init__(
        self,
        model_path: str,
        mmproj_path: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        n_ctx: int = 4096,
        gpu_layers: int = 0,
    ) -> None:
        try:
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import (
                LlamaChatCompletionHandlerNotFoundException,
                LlamaChatCompletionHandlerRegistry,
            )
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ImportError(
                "MiniCPMGGUFClient requires llama-cpp-python. Install it via 'pip install llama-cpp-python'."
            ) from exc

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"MiniCPMGGUFClient could not find model checkpoint at {model_file}")

        mmproj_file: Optional[Path] = None
        if mmproj_path:
            mmproj_file = Path(mmproj_path)
            if not mmproj_file.exists():
                raise FileNotFoundError(f"MiniCPMGGUFClient could not find mmproj file at {mmproj_file}")

        llama_kwargs = {
            "model_path": str(model_file),
            "n_ctx": n_ctx,
            "n_gpu_layers": gpu_layers,
        }
        chat_format: Optional[str] = None
        try:
            registry = LlamaChatCompletionHandlerRegistry()
        except Exception:  # pragma: no cover - registry access should succeed in normal installs
            registry = None
        if registry is not None:
            for candidate in ("minicpm", "qwen", "chatml"):
                try:
                    registry.get_chat_completion_handler_by_name(candidate)
                except LlamaChatCompletionHandlerNotFoundException:
                    continue
                except Exception:  # pragma: no cover - unexpected registry failure
                    continue
                chat_format = candidate
                break

        if chat_format is not None:
            llama_kwargs["chat_format"] = chat_format
            logger.debug("MiniCPMGGUFClient using chat_format=%s", chat_format)
        else:
            logger.warning(
                "MiniCPMGGUFClient could not locate a dedicated chat format; falling back to raw prompts"
            )
        if mmproj_file is not None:
            llama_kwargs["mmproj_path"] = str(mmproj_file)

        self._llama = Llama(**llama_kwargs)
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._system_prompt = (
            "You are a medical vision-language assistant that extracts structured JSON following a provided schema."
        )

    def extract_structured_json(self, doc_image: bytes, ocr_text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        image = self._load_image(doc_image)
        prompt = self._build_schema_prompt(ocr_text, schema)
        completion = self._generate_response(image, prompt)
        return self._parse_json(completion, schema)

    def extract_tables(self, doc_image: bytes, ocr_data: OCRResult) -> List[Dict[str, Any]]:
        tables: List[Dict[str, Any]] = []
        for table in ocr_data.tables:
            tables.append({"text": table["text"], "bbox": table["bbox"], "confidence": 0.5})
        return tables

    def classify_document_type(self, doc_image: bytes, ocr_text: str) -> str:
        image = self._load_image(doc_image)
        prompt = (
            "Classify the medical document. Reply with exactly one of: prescription, lab_report, ultrasound, mixed."
        )
        response = self._generate_response(image, prompt)
        for label in ["prescription", "lab_report", "ultrasound", "mixed"]:
            if label in response.lower():
                return label
        return "mixed"

    def _load_image(self, doc_image: bytes) -> Image.Image:
        return Image.open(BytesIO(doc_image)).convert("RGB")

    def _build_schema_prompt(self, ocr_text: str, schema: Dict[str, Any]) -> str:
        schema_description = json.dumps(schema, indent=2)
        return (
            f"{self._system_prompt} Return JSON matching the schema. "
            f"Fill missing fields with null when not present.\n\nSchema:\n{schema_description}\n\nOCR Text:\n{ocr_text}\n"
            "Respond with JSON only."
        )

    def _encode_image(self, image: Image.Image) -> str:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _generate_response(self, image: Image.Image, prompt: str) -> str:
        image_b64 = self._encode_image(image)
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self._system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        completion = self._llama.create_chat_completion(
            messages=messages,
            max_tokens=self._max_new_tokens,
            temperature=self._temperature,
        )
        content = completion["choices"][0]["message"].get("content", "")
        if isinstance(content, list):
            text_parts: List[str] = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict):
                    text_value = part.get("text") or part.get("type")
                    if text_value:
                        text_parts.append(str(text_value))
            content = "".join(text_parts)
        elif isinstance(content, dict):
            content = content.get("text", "")
        return str(content).strip()

    def _parse_json(self, completion: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("MiniCPM GGUF completion (first 400 chars): %s", completion[:400])
        for candidate in reversed(_extract_json_candidates(completion)):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                repaired = _repair_json_candidate(candidate)
                if repaired is not None:
                    parsed = repaired
                else:
                    continue
            return DummyVLMClient()._attach_confidence_scaffold(parsed)
        logger.warning("MiniCPM GGUF response did not contain JSON; returning empty scaffold")
        return DummyVLMClient()._attach_confidence_scaffold(json.loads(json.dumps(schema)))


class DocumentExtractionPipeline:
    """High-level orchestrator coordinating OCR outputs with the VLM client."""

    def __init__(self, vlm_client: VLMClient) -> None:
        # Inject a VLM client so the implementation is swappable.
        self.vlm_client = vlm_client

    def run(self, document_images: List[bytes], ocr_result: OCRResult) -> Dict[str, Any]:
        """Run structured extraction for a multi-page document."""

        predictions: Optional[Dict[str, Any]] = None
        for page_index, image_bytes in enumerate(document_images):
            logger.info("Extracting structured data via VLM for page %d", page_index)
            page_prediction = self.vlm_client.extract_structured_json(
                doc_image=image_bytes,
                ocr_text=ocr_result.full_text,
                schema=EXPECTED_SCHEMA,
            )
            predictions = self._merge_predictions(predictions, page_prediction)
        if predictions is None:
            predictions = self._empty_prediction()
        predictions = self._postprocess(predictions)
        return predictions

    def _merge_predictions(self, base: Optional[Dict[str, Any]], incoming: Dict[str, Any]) -> Dict[str, Any]:
        # Combine page-level predictions by preferring higher-confidence entries when available.
        if base is None:
            return incoming
        for section in ["patient", "metadata"]:
            for key, value in incoming.get(section, {}).items():
                incoming_conf = value.get("confidence", 0.0)
                base_value = base[section].get(key, {"confidence": 0.0})
                if incoming_conf >= base_value.get("confidence", 0.0):
                    base[section][key] = value
        for list_section in ["lab_tests", "diagnoses", "medications"]:
            base[list_section].extend(incoming.get(list_section, []))
        return base

    def _empty_prediction(self) -> Dict[str, Any]:
        # Generate a skeleton prediction with null-valued confidence structures.
        null_payload = json.loads(json.dumps(EXPECTED_SCHEMA))
        return DummyVLMClient()._attach_confidence_scaffold(null_payload)

    def _postprocess(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        # Apply quick heuristics such as deduplicating lab tests by name.
        seen_names = set()
        unique_tests = []
        for test in predictions.get("lab_tests", []):
            name = (test.get("name") or {}).get("value")
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            unique_tests.append(test)
        predictions["lab_tests"] = unique_tests
        return predictions
