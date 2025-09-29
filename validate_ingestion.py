import json
from pathlib import Path

def validate_ingestion(jsonl_path="data/pages.jsonl"):
    # Ensure the file exists
    if not Path(jsonl_path).exists():
        print(f"Error: {jsonl_path} not found. Please verify the ingestion process.")
        return

    total_pages = 0
    empty_pages = 0
    ocr_pages = 0
    malformed_pages = 0
    table_pages = 0
    max_char_count = 0
    min_char_count = float('inf')

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            try:
                page = json.loads(line.strip())
                total_pages += 1

                # Check required fields
                required_fields = ["doc_id", "page", "text", "is_ocr", "char_count"]
                if not all(field in page for field in required_fields):
                    print(f"Warning: Line {line_num} missing required fields: {page}")
                    malformed_pages += 1
                    continue

                # Validate doc_id and page
                if page["doc_id"] != "field.pdf" or not isinstance(page["page"], int) or page["page"] < 1:
                    print(f"Warning: Line {line_num} has invalid doc_id or page: {page['doc_id']}, {page['page']}")
                    malformed_pages += 1

                # Check text content
                text = page["text"].strip()
                if not text:
                    print(f"Warning: Line {line_num} has empty text (page {page['page']})")
                    empty_pages += 1
                elif page["char_count"] != len(text):
                    print(f"Warning: Line {line_num} char_count ({page['char_count']}) mismatches text length ({len(text)})")
                    malformed_pages += 1

                # Check OCR flag
                if page["is_ocr"]:
                    print(f"Note: Line {line_num} (page {page['page']}) used OCR")
                    ocr_pages += 1

                # Check tables
                if page.get("tables") and isinstance(page["tables"], list):
                    table_pages += 1
                    if not all(isinstance(row, list) for row in page["tables"]):
                        print(f"Warning: Line {line_num} has malformed tables: {page['tables']}")
                        malformed_pages += 1
                elif "tables" in page and not page["tables"]:
                    print(f"Note: Line {line_num} (page {page['page']}) has empty tables field")

                # Track character stats
                char_count = page["char_count"]
                max_char_count = max(max_char_count, char_count)
                min_char_count = min(min_char_count, char_count)

            except json.JSONDecodeError as e:
                print(f"Error: Line {line_num} is not valid JSON: {line.strip()} - {str(e)}")
                malformed_pages += 1
                continue

    # Summary report
    print("\nIngestion Validation Report")
    print(f"Total pages processed: {total_pages}")
    print(f"Empty pages: {empty_pages} (e.g., page 2 with just 'Page 2 of 44')")
    print(f"Pages with OCR: {ocr_pages}")
    print(f"Pages with tables: {table_pages}")
    print(f"Malformed pages: {malformed_pages} (check warnings above)")
    print(f"Character count range: {min_char_count} to {max_char_count}")
    print(f"Ingestion status: {'Passed' if malformed_pages == 0 and empty_pages == 0 else 'Failed - Review warnings'}")

    # Additional check: Expected 44 pages based on PDF
    if total_pages != 44:
        print(f"Warning: Expected 44 pages but found {total_pages}. Verify PDF page count.")

# Run validation
if __name__ == "__main__":
    validate_ingestion()