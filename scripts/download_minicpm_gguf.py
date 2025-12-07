"""Helper script to download MiniCPM-V 2.6 GGUF checkpoints on demand."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:  # pragma: no cover - optional dependency guard
    raise SystemExit(
        "huggingface-hub is required to download MiniCPM GGUF assets. Install it via 'pip install huggingface-hub'."
    ) from exc

REPO_ID = "openbmb/MiniCPM-V-2_6-gguf"
MMPROJ_FILENAME = "mmproj-model-f16.gguf"
QUANTIZED_WEIGHTS: Dict[str, str] = {
    "q2_k": "ggml-model-Q2_K.gguf",
    "iq3_xs": "ggml-model-IQ3_XS.gguf",
    "iq3_s": "ggml-model-IQ3_S.gguf",
    "q3_k": "ggml-model-Q3_K.gguf",
    "q4_k": "ggml-model-Q4_K.gguf",
    "q4_k_m": "ggml-model-Q4_K_M.gguf",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MiniCPM GGUF checkpoints into the local models directory")
    parser.add_argument(
        "--quant",
        choices=sorted(QUANTIZED_WEIGHTS.keys()),
        default="q2_k",
        help="Quantized weight file to download (lower is smaller, but may be less accurate)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory where GGUF files should be stored",
    )
    parser.add_argument(
        "--skip-mmproj",
        action="store_true",
        help="Skip downloading the mmproj file (only do this if you already have it)",
    )
    return parser.parse_args()


def download_file(filename: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Already present: {destination}")
        return destination
    print(f"Downloading {filename} …")
    path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=str(destination.parent),
            local_dir_use_symlinks=False,
        )
    )
    if path != destination:
        # hf_hub_download may reuse the cache directory; ensure the file ends up at the requested path.
        destination.write_bytes(path.read_bytes())
    print(f"Saved to {destination} ({destination.stat().st_size / (1024 ** 2):.2f} MB)")
    return destination


def main() -> None:
    args = parse_args()
    weight_filename = QUANTIZED_WEIGHTS[args.quant]
    output_dir = args.output_dir

    # Download quantized weights.
    download_file(weight_filename, output_dir / weight_filename)

    if not args.skip_mmproj:
        download_file(MMPROJ_FILENAME, output_dir / MMPROJ_FILENAME)


if __name__ == "__main__":  # pragma: no cover - script entry point guard
    try:
        main()
    except KeyboardInterrupt:
        print("Download interrupted", file=sys.stderr)
        sys.exit(1)
