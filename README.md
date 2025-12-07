# Multimodal Medical Report Extraction & Normalization Pipeline

## Overview
This repository contains a fully scaffolded Python project that ingests the `ekacare/medical_records_parsing_validation_set` dataset, applies OCR and pluggable VLM-based extraction, normalizes entities to clinical ontologies, exports knowledge-graph assets for Neo4j, computes evaluation metrics, and exposes a Streamlit demo for human-in-the-loop validation.

## Project Structure
```
tanit-medical-pipeline/
├── pipeline/
│   ├── ingest.py              # Dataset loading utilities
│   ├── ocr_layout.py          # OCR + layout analysis helpers
│   ├── extraction_vlm.py      # VLM abstraction and extraction pipeline
│   ├── normalization.py       # Ontology normalization and unit conversion
│   └── to_graph.py            # Neo4j export helpers
├── ontologies/                # Lightweight ontology dictionaries
├── evaluation/compute_metrics.py
├── app/demo_streamlit.py      # Interactive demo application
├── notebook/demo.ipynb        # Notebook scaffold for experimentation
├── report/report_template.md  # 5-page report template
├── requirements.txt
├── Dockerfile
└── README.md
```

## Quickstart
1. **Install system dependencies** (Tesseract, poppler). On Ubuntu: `sudo apt-get install tesseract-ocr libtesseract-dev poppler-utils`.
2. **Create a virtual environment** and install Python dependencies (the requirements include PyTorch, Hugging Face transformers, and llama-cpp-python for local MiniCPM support, so the install may take several minutes):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Download the dataset** (handled automatically by the ingestor when you first run the pipeline).

## Running the Pipeline End-to-End
```bash
python -m evaluation.compute_metrics --run-pipeline --output-dir artifacts
```
This command downloads all 288 documents, runs OCR + dummy VLM extraction, normalizes entities, exports graph artifacts, and writes `artifacts/metrics.csv` with per-document metrics. To execute the pipeline with MiniCPM-V via Hugging Face Transformers (default model `openbmb/MiniCPM-V-2_6-int4`), run:

```bash
python -m evaluation.compute_metrics --run-pipeline --output-dir artifacts --vlm-backend minicpmv --minicpm-device cuda:0
```
Set `--minicpm-device cpu` to execute on CPU (significantly slower). Quantized checkpoints (int4/int8) minimize VRAM requirements and are suitable for publishing within an open-source workflow.

When running on native Windows (or any environment without `bitsandbytes`), download a lightweight GGUF checkpoint and use the llama.cpp-backed client. The helper script fetches the smallest supported quantization (≈2.9 GB weights + 1.0 GB projector) on demand and keeps the files out of Git:

```bash
# fetches ggml-model-Q2_K.gguf (2.9 GB) and mmproj-model-f16.gguf (1.0 GB) into models/
python -m scripts.download_minicpm_gguf --quant q2_k

# run the pipeline against the downloaded assets
python -m evaluation.compute_metrics --run-pipeline --output-dir artifacts \
   --vlm-backend minicpmv_gguf \
   --minicpm-gguf-path models/ggml-model-Q2_K.gguf \
   --minicpm-gguf-mmproj models/mmproj-model-f16.gguf
```
Tune `--minicpm-gguf-gpu-layers` to offload layers to the GPU (set to 0 for CPU-only inference). The `.gitignore` already excludes `models/` and `artifacts/`, so large binaries and evaluation outputs will not be committed to GitHub.

## Streamlit Demo
```bash
streamlit run app/demo_streamlit.py
```
Upload a new document (image/PDF) to inspect OCR text, extracted JSON, normalized entities, and generated graph triplets.

## Neo4j Integration
After running the pipeline, you will find `nodes.csv`, `edges.csv`, and `neo4j_import.cypher` in `artifacts/graph/`. Copy these files into Neo4j's import directory, then execute the generated Cypher script to load the graph and run sample fertility analytics queries.

## Docker Usage
Build and run the containerized environment:
```bash
docker build -t tanit-medical-pipeline .
docker run -it --rm tanit-medical-pipeline
```
The default container command prints the evaluation script help text. Override the command as needed to process documents inside the container.

## Extending the VLM Client
The project ships with three interchangeable clients:

- `DummyVLMClient` (baseline keyword heuristics, no external calls).
- `MiniCPMVClient` (Hugging Face Transformers integration for MiniCPM-V 2.6, ideal when `bitsandbytes` is available).
- `MiniCPMGGUFClient` (llama.cpp GGUF integration for MiniCPM-V, runs natively on Windows/macOS/Linux without `bitsandbytes`).

Instantiate the desired client manually (e.g., `DocumentExtractionPipeline(MiniCPMVClient())`) or pass `--vlm-backend {dummy,minicpmv,minicpmv_gguf}` to the evaluation CLI. Extend the interface with your own implementation when targeting a different provider.

## Testing & Validation
- Verify OCR quality by inspecting the Streamlit demo output.
- Use `evaluation/compute_metrics.py` to compute entity and relation scores across the full dataset.
- Extend `ontologies/` with additional coverage to improve normalization accuracy.

## License & Usage
Ensure you have the right to process the dataset and comply with the associated licenses. The project is scaffolded for research purposes and includes TODO markers for production hardening.
