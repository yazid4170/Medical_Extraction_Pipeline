"""Streamlit app offering an interactive interface for the medical pipeline."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import List
import sys

# Ensure the project root is importable when Streamlit runs from other directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import streamlit as st
from PIL import Image

from pipeline.extraction_vlm import DocumentExtractionPipeline, DummyVLMClient
from pipeline.normalization import NormalizationEngine
from pipeline.ocr_layout import OCRLayoutEngine
from pipeline.to_graph import GraphExporter

st.set_page_config(page_title="Medical Report Extraction Demo", layout="wide")

# Initialize reusable pipeline components once to avoid repeated heavy setup.
OCR_ENGINE = OCRLayoutEngine()
VLM_PIPELINE = DocumentExtractionPipeline(DummyVLMClient())
ONTOLOGY_DIR = Path(__file__).resolve().parents[1] / "ontologies"
NORMALIZER = NormalizationEngine(ONTOLOGY_DIR)
GRAPH_OUTPUT_DIR = Path("artifacts/graph")
GRAPH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_EXPORTER = GraphExporter(GRAPH_OUTPUT_DIR)


def _read_uploaded_file(uploaded_file) -> List[bytes]:
    """Read the uploaded file and return a list of page images in bytes."""

    payload = uploaded_file.read()
    # Attempt to treat the upload as a single-page image; PDF handling can be added later.
    try:
        image = Image.open(BytesIO(payload)).convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return [buffer.getvalue()]
    except Exception:  # pragma: no cover - UI fallback
        st.warning("Non-image uploads require additional PDF handling. TODO: integrate pdf2image.")
        return []


def _display_image(image_bytes: bytes) -> None:
    """Render the uploaded image in the Streamlit UI."""

    image = Image.open(BytesIO(image_bytes))
    st.image(image, caption="Uploaded Document", use_column_width=True)


st.title("Multimodal Medical Report Extraction")

uploaded_file = st.file_uploader("Upload a medical report (PNG/JPEG/PDF)")
if uploaded_file is not None:
    image_bytes_list = _read_uploaded_file(uploaded_file)
    if not image_bytes_list:
        st.stop()

    with st.spinner("Running OCR and extraction..."):
        ocr_result = OCR_ENGINE.run_with_fallback(image_bytes_list)
        predictions = VLM_PIPELINE.run(image_bytes_list, ocr_result)
        normalized = NORMALIZER.normalize_document(predictions)
        GRAPH_EXPORTER.export({"demo": normalized})

    st.subheader("Document Preview")
    _display_image(image_bytes_list[0])

    st.subheader("OCR Text")
    st.text_area("Recognized Text", value=ocr_result.full_text, height=200)

    st.subheader("Structured JSON Output")
    st.json(predictions)

    st.subheader("Normalized Entities")
    st.json(normalized)

    st.subheader("Knowledge Graph Triplets")
    _, edges = GRAPH_EXPORTER.build_graph("demo", normalized)
    st.table([{"start": edge.start_id, "type": edge.rel_type, "end": edge.end_id} for edge in edges])

    st.success("Pipeline run complete. Neo4j CSVs updated under artifacts/graph.")
else:
    st.info("Upload a document to start the extraction pipeline.")
