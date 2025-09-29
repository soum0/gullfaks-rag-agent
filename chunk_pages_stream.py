"""
chunk_pages_stream
Streaming chunker:
  reads data/pages.jsonl
  writes data/chunks.jsonl incrementally
  supports text and table chunking

Usage:
  python chunk_pages_stream.py --pages data/pages.jsonl --out_dir data --chunk_size 512 --overlap 100
"""
import argparse
import json
import logging
import gc
from pathlib import Path
from typing import List, Tuple, Dict, Union

def char_chunk_text(text: str, chunk_size: int, overlap: int) -> List[Tuple[int, int, str]]:
    """Chunk text into overlapping snippets by character count."""
    if not text:
        return []
    chunks: List[Tuple[int, int, str]] = []
    start = 0
    while True:
        end = min(start + chunk_size, len(text))
        snippet = text[start:end].strip()
        chunks.append((start, end, snippet))
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks

def table_chunk_text(tables: List[List[str]], chunk_size: int) -> List[Dict]:
    """Chunk tables into rows or groups based on chunk_size (rows per chunk)."""
    if not tables or not any(tables):
        return []
    chunks = []
    for i, table in enumerate(tables):
        for j in range(0, len(table), chunk_size):
            chunk = table[j:j + chunk_size]
            if chunk:  # Only include non-empty chunks
                chunks.append({"table_idx": i, "rows": chunk})
    return chunks

def setup_logging(verbose: bool = False) -> logging.Logger:
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)

def main(args):
    logger = setup_logging(args.verbose)
    pages_path = Path(args.pages)
    if not pages_path.exists():
        raise FileNotFoundError(f"Input file not found: {pages_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "chunks.jsonl"

    # Handle resumability and overwriting
    checkpoint_file = out_dir / "checkpoint.txt"
    start_line = 0
    if args.resume and checkpoint_file.exists():
        with checkpoint_file.open("r") as f:
            start_line = int(f.read().strip() or 0)
        logger.info(f"Resuming from line {start_line}")
        mode = "a"  # Append mode for resume
    else:
        if out_jsonl.exists() and not args.append:
            out_jsonl.unlink()
        mode = "a" if args.append else "w"

    count = 0
    page_count = 0
    processed_lines = 0
    json_dumper = json.dumps  # For minor speedup

    with pages_path.open("r", encoding="utf8") as fin, out_jsonl.open(mode, encoding="utf8") as fout:
        for line_num, line in enumerate(fin):
            if line_num < start_line:
                continue
            if not line.strip():
                continue
            try:
                page = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON at line {line_num + 1}")
                continue

            doc_id = page.get("doc_id")
            page_no = page.get("page")
            text = page.get("text", "")
            tables = page.get("tables", [])
            is_ocr = page.get("is_ocr", False)

            # Process text chunks
            if isinstance(text, str) and text.strip():
                chunks = char_chunk_text(text, args.chunk_size, args.overlap)
                for i, (s, e, txt) in enumerate(chunks):
                    chunk_id = f"{doc_id}_p{page_no}_c{i}"
                    out = {
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "page": page_no,
                        "start_char": int(s),
                        "end_char": int(e),
                        "text": txt,
                        "type": "text",
                        "is_ocr": is_ocr
                    }
                    fout.write(json_dumper(out, ensure_ascii=False) + "\n")
                    count += 1

            # Process table chunks
            if isinstance(tables, list) and tables:
                table_chunks = table_chunk_text(tables, args.table_chunk_size)
                for i, chunk in enumerate(table_chunks):
                    chunk_id = f"{doc_id}_p{page_no}_t{i}"
                    out = {
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "page": page_no,
                        "table_idx": chunk["table_idx"],
                        "rows": chunk["rows"],
                        "type": "table",
                        "is_ocr": is_ocr
                    }
                    fout.write(json_dumper(out, ensure_ascii=False) + "\n")
                    count += 1

            # Flush after each page
            fout.flush()
            page_count += 1
            processed_lines += 1

            # Progress logging
            if args.verbose and page_count % 100 == 0:
                logger.info(f"Processed {page_count} pages, generated {count} chunks so far")

            # Checkpoint and GC periodically
            if processed_lines % 100 == 0:
                if args.resume:
                    with checkpoint_file.open("w") as f:
                        f.write(str(line_num + 1))
                if page_count % args.gc_every == 0:
                    gc.collect()

    # Final checkpoint
    if args.resume:
        with checkpoint_file.open("w") as f:
            f.write(str(line_num + 1 if 'line_num' in locals() else 0))

    logger.info(f"Wrote {count} chunks to {out_jsonl}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Streaming text chunker for JSONL pages.")
    p.add_argument("--pages", default="data/pages.jsonl", help="Input pages JSONL file")
    p.add_argument("--out_dir", default="data", help="Output directory")
    p.add_argument("--chunk_size", type=int, default=512, help="Chunk size in characters for text")
    p.add_argument("--overlap", type=int, default=100, help="Overlap in characters for text")
    p.add_argument("--table_chunk_size", type=int, default=5, help="Max rows per table chunk")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint (append mode)")
    p.add_argument("--append", action="store_true", help="Append to existing output (ignores resume)")
    p.add_argument("--gc_every", type=int, default=100, help="GC every N pages")
    args = p.parse_args()

    # Validation
    if args.chunk_size <= args.overlap:
        raise ValueError("chunk_size must be greater than overlap")
    if args.table_chunk_size <= 0:
        raise ValueError("table_chunk_size must be positive")

    main(args)