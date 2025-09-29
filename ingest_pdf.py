#!/usr/bin/env python3
"""
ingest_pdf.py

PDF ingestion + OCR utility for RAG pipeline.
Saves page-level text with provenance (doc_id, page, is_ocr, char_count) and tables.

Usage examples:
  python ingest_pdf.py --input /Users/soumsingh/Desktop/SPG/field.pdf --out_dir ./data --ocr True
  python ingest_pdf.py --input_dir ./pdfs --out_dir ./data --ocr True
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict
import logging
from tqdm import tqdm
from dotenv import load_dotenv

# Third-party imports
try:
    import pdfplumber
except Exception as e:
    raise ImportError("pdfplumber is required. Install: pip install pdfplumber") from e

try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None

try:
    import fitz  # pymupdf
except Exception:
    fitz = None

import pandas as pd

# Load environment variables from .env file
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Load Groq API key (for potential use in RAG pipeline)
GROQ_KEY = os.environ.get("GROQ_API_KEY")
GROQ_BASE = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
if not GROQ_KEY:
    logging.warning("GROQ_API_KEY not set. If Groq is needed later in the pipeline, set it in .env or environment.")
else:
    logging.info("Groq API key found (ready for RAG pipeline).")

# Check Tesseract installation
def check_tesseract():
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        logging.error("Tesseract is not installed or not in PATH. Install via: brew install tesseract")
        sys.exit(1)

def render_page_to_image_pdfplumber(page, resolution: int = 150):
    try:
        img_obj = page.to_image(resolution=resolution)
        pil = getattr(img_obj, "original", None)
        if pil is not None:
            return pil
    except Exception:
        pass
    return None

def render_page_to_image_fitz(pdf_path: str, page_no: int, zoom: float = 2.0):
    if fitz is None:
        return None
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_no - 1)  # 0-indexed
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        mode = "RGB" if pix.n < 4 else "RGBA"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        doc.close()
        return img
    except Exception:
        return None

def ocr_image_to_text(img: "PIL.Image.Image", lang: str = "eng") -> str:
    if pytesseract is None:
        raise RuntimeError("pytesseract not available. Install pytesseract and ensure tesseract is on PATH.")
    text = pytesseract.image_to_string(img, lang=lang)
    return "\n".join([line.strip() for line in text.splitlines() if line.strip()])

def extract_pages_from_pdf(pdf_path: str, do_ocr: bool = True, ocr_lang: str = "eng") -> List[Dict]:
    logging.info("Processing PDF: %s", pdf_path)
    pages_out = []
    doc_id = Path(pdf_path).name

    with pdfplumber.open(pdf_path) as pdf:
        for i in tqdm(range(len(pdf.pages)), desc=f"Processing {doc_id}"):
            page = pdf.pages[i]
            page_no = i + 1
            try:
                text = page.extract_text(x_tolerance=2) or ""
            except Exception:
                text = page.extract_text() or ""

            text = "\n".join([ln.strip() for ln in text.splitlines() if ln.strip()]) if text else ""
            is_ocr = False
            tables = page.extract_tables() or []  # Extract tables, default to empty list if None

            if tables:
                # Clean and normalize table data
                tables = [
                    [str(cell).strip() if cell is not None else "" for cell in row if cell is not None]
                    for row in tables if row
                ]
                logging.info("Extracted %d tables from page %d", len(tables), page_no)
            else:
                logging.debug("No tables detected on page %d", page_no)

            if not text and do_ocr:
                logging.info("No selectable text on %s page %d — running OCR", doc_id, page_no)
                pil_img = render_page_to_image_pdfplumber(page, resolution=150)
                if pil_img is None:
                    pil_img = render_page_to_image_fitz(pdf_path, page_no - 1, zoom=2.0)
                if pil_img is None:
                    logging.warning("Could not render page %d to image for OCR (no renderer available).", page_no)
                    ocr_text = ""
                else:
                    try:
                        ocr_text = ocr_image_to_text(pil_img, lang=ocr_lang)
                        ocr_text = "\n".join([ln.strip() for ln in ocr_text.splitlines() if ocr_text])
                    except Exception as e:
                        logging.exception("Error running OCR on %s page %d: %s", doc_id, page_no, e)
                        ocr_text = ""
                if ocr_text:
                    text = ocr_text
                    is_ocr = True

            pages_out.append({
                "doc_id": doc_id,
                "page": page_no,
                "text": text,
                "tables": tables,  # Now contains cleaned lists
                "is_ocr": bool(is_ocr),
                "char_count": len(text)
            })
    logging.info("Finished processing %s — pages: %d", doc_id, len(pages_out))
    return pages_out

def process_input_path(input_path: str, output_dir: str, do_ocr: bool = True, ocr_lang: str = "eng"):
    if do_ocr:
        check_tesseract()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = []
    input_path = Path(input_path)
    if input_path.is_file():
        pdf_files = [str(input_path)]
    elif input_path.is_dir():
        pdf_files = sorted([str(p) for p in input_path.glob("*.pdf")])
    else:
        raise FileNotFoundError(f"Input path {input_path} not found")

    all_pages = []
    for pdf in pdf_files:
        try:
            pages = extract_pages_from_pdf(pdf, do_ocr=do_ocr, ocr_lang=ocr_lang)
            all_pages.extend(pages)
        except Exception as e:
            logging.exception("Failed to process %s: %s", pdf, e)

    jsonl_path = output_dir / "pages.jsonl"
    with open(jsonl_path, "w", encoding="utf8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    df = pd.DataFrame(all_pages)
    parquet_path = output_dir / "pages.parquet"
    df.to_parquet(parquet_path, index=False)

    logging.info("Saved %d pages to %s (jsonl) and %s (parquet)", len(all_pages), jsonl_path, parquet_path)
    return {"jsonl": str(jsonl_path), "parquet": str(parquet_path)}

def cli():
    parser = argparse.ArgumentParser(description="PDF ingestion + OCR for RAG pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="Path to a single PDF file")
    group.add_argument("--input_dir", help="Path to a folder containing PDFs")
    parser.add_argument("--out_dir", default="./data", help="Output folder for JSONL & parquet")
    parser.add_argument("--ocr", default=True, type=lambda x: x.lower() in ("1", "true", "yes"), help="Whether to run OCR on scanned pages (default: True)")
    parser.add_argument("--ocr_lang", default="eng", help="tesseract OCR language code (default 'eng')")
    args = parser.parse_args()
    input_path = args.input or args.input_dir
    result = process_input_path(input_path, args.out_dir, do_ocr=args.ocr, ocr_lang=args.ocr_lang)
    print("Wrote:", result)

if __name__ == "__main__":
    cli()