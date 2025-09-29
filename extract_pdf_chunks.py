# extract_pdf_chunks.py (updated)
import pdfplumber
import json

def extract_chunks(pdf_path, output_path):
    with pdfplumber.open(pdf_path) as pdf:
        chunks = []
        for page_num, page in enumerate(pdf.pages, 1):
            # Extract text
            text = page.extract_text()
            if text:
                chunks.append({
                    "chunk_id": f"field.pdf_p{page_num}_c0",
                    "doc_id": "field.pdf",
                    "page": page_num,
                    "type": "text",
                    "text": text.strip()
                })
            # Extract tables as a single chunk per page
            tables = page.extract_tables()
            for table_idx, table in enumerate(tables or []):
                if table:
                    # Convert table to a single string
                    content = "\n".join([" | ".join(str(cell) if cell is not None else "" for cell in row) for row in table if any(str(cell) if cell is not None else "" for cell in row)])
                    chunks.append({
                        "chunk_id": f"field.pdf_p{page_num}_c{table_idx + 1}",
                        "doc_id": "field.pdf",
                        "page": page_num,
                        "type": "table",
                        "text": content  # Store as text instead of rows to avoid splitting
                    })
        with open(output_path, "w", encoding="utf8") as fout:
            for chunk in chunks:
                fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    pdf_path = "/Users/soumsingh/Desktop/SPG/field.pdf"
    output_path = "chunks.jsonl"
    extract_chunks(pdf_path, output_path)