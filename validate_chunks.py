"""
validate_chunks.py
Validates the chunking output from chunks.jsonl.

Usage:
  python validate_chunks.py --chunks data/chunks.jsonl --pages data/pages.jsonl
"""
import argparse
import json
from pathlib import Path
import logging
from typing import Dict

def setup_logging(verbose: bool = False) -> logging.Logger:
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)

def validate_chunks(chunks_path: Path, pages_path: Path, verbose: bool = False) -> Dict:
    """Validate the chunks.jsonl file against the original pages.jsonl."""
    logger = setup_logging(verbose)
    report = {
        "total_chunks": 0,
        "valid_chunks": 0,
        "empty_chunks": 0,
        "malformed_chunks": 0,
        "missing_fields": [],
        "page_coverage": set(),
        "validation_status": "Passed"
    }

    # Load pages for reference (to check text boundaries)
    pages_data = {}
    with pages_path.open("r", encoding="utf8") as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                page = json.loads(line)
                pages_data[(page["doc_id"], page["page"])] = page["text"]
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid page data in {pages_path}")

    # Validate chunks
    if not chunks_path.exists():
        logger.error(f"Chunks file not found: {chunks_path}")
        report["validation_status"] = "Failed"
        return report

    with chunks_path.open("r", encoding="utf8") as fin:
        for line_num, line in enumerate(fin, 1):
            report["total_chunks"] += 1
            if not line.strip():
                report["empty_chunks"] += 1
                continue

            try:
                chunk = json.loads(line)
                required_fields = {"chunk_id", "doc_id", "page", "type"}
                if chunk["type"] == "text":
                    required_fields.update({"start_char", "end_char", "text"})
                elif chunk["type"] == "table":
                    required_fields.update({"table_idx", "rows"})

                missing = required_fields - set(chunk.keys())
                if missing:
                    report["missing_fields"].append(f"Line {line_num}: Missing {missing}")
                    report["malformed_chunks"] += 1
                    continue

                # Validate text chunk boundaries
                if chunk["type"] == "text":
                    doc_id, page_no = chunk["doc_id"], chunk["page"]
                    orig_text = pages_data.get((doc_id, page_no), "")
                    start, end = chunk["start_char"], chunk["end_char"]
                    chunk_text = chunk["text"]
                    if start < 0 or end > len(orig_text) or chunk_text != orig_text[start:end].strip():
                        logger.warning(f"Line {line_num}: Invalid text boundaries for {doc_id}_p{page_no}")
                        report["malformed_chunks"] += 1
                    if not chunk_text.strip():
                        report["empty_chunks"] += 1

                # Validate page coverage
                report["page_coverage"].add((chunk["doc_id"], chunk["page"]))

                report["valid_chunks"] += 1

            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed JSON at line {line_num}")
                report["malformed_chunks"] += 1
                continue
            except Exception as e:
                logger.error(f"Unexpected error at line {line_num}: {e}")
                report["malformed_chunks"] += 1
                continue

    # Cross-check with pages
    expected_pages = set(pages_data.keys())  # Use keys instead of values
    uncovered_pages = expected_pages - report["page_coverage"]
    if uncovered_pages:
        logger.warning(f"Pages not covered by chunks: {uncovered_pages}")
        report["validation_status"] = "Warning"

    if report["malformed_chunks"] > 0 or report["empty_chunks"] > 0:
        report["validation_status"] = "Failed"

    logger.info(f"Validation Report\n"
                f"Total chunks: {report['total_chunks']}\n"
                f"Valid chunks: {report['valid_chunks']}\n"
                f"Empty chunks: {report['empty_chunks']}\n"
                f"Malformed chunks: {report['malformed_chunks']}\n"
                f"Missing fields: {report['missing_fields']}\n"
                f"Validation status: {report['validation_status']}")
    return report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Validate chunking output.")
    p.add_argument("--chunks", default="data/chunks.jsonl", help="Input chunks JSONL file")
    p.add_argument("--pages", default="data/pages.jsonl", help="Input pages JSONL file for reference")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = p.parse_args()

    validate_chunks(Path(args.chunks), Path(args.pages), args.verbose)