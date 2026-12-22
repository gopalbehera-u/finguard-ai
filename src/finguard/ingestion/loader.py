import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from finguard.config import get_settings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
MIN_TEXT_CHARS = 20      # a page with less text than this is treated as scanned
OCR_RENDER_SCALE = 2     # higher = sharper image, slower OCR


@dataclass
class LoadedDocument:
    """One page (PDF) or whole file (txt/md) with its source info."""
    text: str
    source: str                 # file name, used for citations
    page: int | None = None     # page number for PDFs
    doc_hash: str = ""          # hash of the whole file, for change detection
    metadata: dict = field(default_factory=dict)


def file_hash(path: Path) -> str:
    """SHA-256 of the file contents. Changes when the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache
def _get_ocr_engine():
    """Load the OCR engine once. Imported lazily so OCR stays optional."""
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr_image(image) -> tuple[str, float]:
    """Run OCR on a PIL image. Returns (text, average confidence 0-1)."""
    import numpy as np

    result, _ = _get_ocr_engine()(np.array(image.convert("RGB")))
    if not result:
        return "", 0.0
    lines = [item[1] for item in result]
    scores = [float(item[2]) for item in result]
    return "\n".join(lines).strip(), sum(scores) / len(scores)


def load_pdf(path: Path, use_ocr: bool = True) -> list[LoadedDocument]:
    reader = PdfReader(str(path))
    doc_hash = file_hash(path)
    docs: list[LoadedDocument] = []
    pdfium_doc = None  # opened only if a scanned page is found

    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        metadata: dict = {}

        if len(text) < MIN_TEXT_CHARS and use_ocr:
            import pypdfium2 as pdfium

            if pdfium_doc is None:
                pdfium_doc = pdfium.PdfDocument(str(path))
            image = pdfium_doc[i - 1].render(scale=OCR_RENDER_SCALE).to_pil()
            ocr_text, confidence = ocr_image(image)
            if ocr_text:
                text = ocr_text
                metadata = {"ocr": True, "ocr_confidence": round(confidence, 3)}

        if text:
            docs.append(
                LoadedDocument(
                    text=text,
                    source=path.name,
                    page=i,
                    doc_hash=doc_hash,
                    metadata=metadata,
                )
            )
    return docs


def load_text(path: Path) -> list[LoadedDocument]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [LoadedDocument(text=text, source=path.name, doc_hash=file_hash(path))]


def load_file(path: Path) -> list[LoadedDocument]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_directory(directory: Path | None = None) -> list[LoadedDocument]:
    """Load every supported file in a directory (default: data/raw)."""
    directory = directory or get_settings().path("raw_data")
    docs: list[LoadedDocument] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(path))
    return docs