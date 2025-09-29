"""
retrieve_chunks.py
Loads existing vector store, retrieves relevant chunks, and generates answers using Groq API with openai/gpt-oss-20b.

Usage:
  python retrieve_chunks.py --chunks data/chunks.jsonl --out_dir data --model all-MiniLM-L6-v2 --query "What are the remaining oil reserves?" --verbose
"""
import argparse
import json
from pathlib import Path
import logging
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()  # Load .env file

def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)

def load_or_embed_chunks(chunks_path: Path, out_dir: Path, model_name: str = "all-MiniLM-L6-v2", verbose: bool = False):
    logger = setup_logging(verbose)
    
    # Load or embed chunks (reuse existing index if present)
    index_path = out_dir / "chunk_index.faiss"
    metadata_path = out_dir / "chunk_metadata.jsonl"
    
    if index_path.exists() and metadata_path.exists():
        logger.info("Loading existing vector store...")
        index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf8") as fin:
            metadata = [json.loads(line) for line in fin]
        chunks_data = [item["content"] for item in metadata]
    else:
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
                        content = " | ".join([" : ".join(row) for row in chunk["rows"]])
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
            return None, None, None

        logger.info(f"Generating embeddings for {len(chunks_data)} chunks...")
        embeddings = model.encode(chunks_data, show_progress_bar=verbose, convert_to_numpy=True)

        # Create and save FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings)
        index.add(embeddings.astype('float32'))
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(out_dir / "chunk_index.faiss"))
        
        # Save metadata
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

    return index, chunks_data, metadata

def retrieve(index, model, query: str, metadata, k: int = 5):
    logger = setup_logging(True)
    query_embedding = model.encode([query])
    faiss.normalize_L2(query_embedding.astype('float32'))
    distances, indices = index.search(query_embedding, k)
    results = [(metadata[i], d) for i, d in zip(indices[0], distances[0])]
    logger.info(f"Retrieved {len(results)} results for query: '{query}'")
    for result, dist in results:
        logger.info(f"Chunk {result['chunk_id']} (Page {result['page']}, Dist: {dist:.4f}): {result['content'][:100]}...")
    return results

def generate_answer(query: str, results, k: int = 3):
    """Generate an answer using Groq API with openai/gpt-oss-20b."""
    logger = setup_logging(True)
    
    # Load Groq API key
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.error("GROQ_API_KEY not set in .env file.")
        return "Error: API key missing."
    
    # Initialize Groq client
    try:
        client = Groq(api_key=groq_api_key)
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        return f"Error: {e}"
    
    # Select top k results
    top_results = results[:k]
    context = "\n".join([f"Page {r[0]['page']}: {r[0]['content']}" for r in top_results])
    logger.info(f"Context sent to model: {context}")  # Debug: Log full context
    prompt = f"""You are a knowledgeable assistant. Based on the following context from a document, extract and provide the numeric value for the remaining oil reserve estimate in response to the query: '{query}'. If no numeric value is clearly present, state 'No numeric value found in the provided context.'

Context:
{context}

Answer:"""

    try:
        completion = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # Low for factual responses
            max_completion_tokens=200,
            top_p=1,
            reasoning_effort="medium",
            stream=False
        )
        # Check if response contains content
        if completion.choices and completion.choices[0].message and completion.choices[0].message.content:
            answer = completion.choices[0].message.content.strip()
        else:
            answer = "Error: No content generated by the model."
        logger.info(f"Generated answer: {answer}")
        return answer
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return f"Error: {e}"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Manage embeddings and retrieve relevant chunks.")
    p.add_argument("--chunks", default="data/chunks.jsonl", help="Input chunks JSONL file")
    p.add_argument("--out_dir", default="data", help="Output directory for index")
    p.add_argument("--model", default="all-MiniLM-L6-v2", help="Hugging Face embedding model name")
    p.add_argument("--query", default="", help="Query to retrieve relevant chunks")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = p.parse_args()

    # Load or create vector store
    index, chunks_data, metadata = load_or_embed_chunks(Path(args.chunks), Path(args.out_dir), args.model, args.verbose)

    if index is not None and args.query:
        # Load model for query embedding (reuse if just embedded)
        model = SentenceTransformer(args.model)
        results = retrieve(index, model, args.query, metadata)
        answer = generate_answer(args.query, results)
        print(f"\nFinal Answer: {answer}")