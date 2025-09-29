"""
embed_chunks.py
Embeds chunks from chunks.jsonl into a vector store using local Sentence-Transformers.

Usage:
  python embed_chunks.py --chunks data/chunks.jsonl --out_dir data --model all-MiniLM-L6-v2
"""
import argparse
import json
from pathlib import Path
import logging
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer  # Local embedding model

def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)

# embed_chunks.py (partial update)
# embed_chunks.py (partial update)
def embed_chunks(chunks_path: Path, out_dir: Path, model_name: str = "all-MiniLM-L6-v2", verbose: bool = False):
    logger = setup_logging(verbose)
    
    logger.info(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    
    chunks_data = []
    chunk_to_index = {}
    with chunks_path.open("r", encoding="utf8") as fin:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
                if chunk["type"] == "text":
                    content = chunk["text"]
                elif chunk["type"] == "table":
                    content = chunk.get("text", "")  # Use "text" if available, fallback to empty string
                else:
                    logger.warning(f"Skipping unknown chunk type: {chunk.get('type')}")
                    continue
                if content.strip():
                    chunks_data.append(content)
                    chunk_to_index[chunk["chunk_id"]] = {"index": len(chunks_data) - 1, "chunk": chunk}
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed chunk at line {idx + 1}")

    if not chunks_data:
        logger.error("No valid chunks found.")
        return

    logger.info(f"Generating embeddings for {len(chunks_data)} chunks...")
    embeddings = model.encode(chunks_data, show_progress_bar=verbose, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(embeddings)
    index.add(embeddings.astype('float32'))
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "chunk_index.faiss"))
    
    metadata = []
    for chunk_id, info in chunk_to_index.items():
        chunk = info["chunk"]
        content = chunks_data[info["index"]]
        metadata.append({
            "chunk_id": chunk_id,
            "content": content,
            "type": chunk["type"],
            "page": chunk["page"],
            "doc_id": chunk["doc_id"]
        })
    
    with (out_dir / "chunk_metadata.jsonl").open("w", encoding="utf8") as fout:
        for item in metadata:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(f"Embedded {len(chunks_data)} chunks using {model_name} into {out_dir / 'chunk_index.faiss'}")
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Embed chunks using local embeddings.")
    p.add_argument("--chunks", default="data/chunks.jsonl", help="Input chunks JSONL file")
    p.add_argument("--out_dir", default="data", help="Output directory for index")
    p.add_argument("--model", default="all-MiniLM-L6-v2", help="Hugging Face embedding model name")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = p.parse_args()

    embed_chunks(Path(args.chunks), Path(args.out_dir), args.model, args.verbose)