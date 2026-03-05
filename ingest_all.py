import os
import re
import json
import hashlib
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document
from docling.document_converter import DocumentConverter
import camelot


# -------------------------
# CONFIG
# -------------------------
MAX_TOKENS = 400
OVERLAP_TOKENS = 80
MAX_TABLE_ROWS = 50
NUMERIC_PAGE_THRESHOLD = 120  # Only run Docling on pages with many digits


# -------------------------
# UTILITIES
# -------------------------

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def generate_chunk_uid(document, chunk_type, page_start, page_end, chunk_index, content):
    raw = f"{document}|{chunk_type}|{page_start}|{page_end}|{chunk_index}|{json.dumps(content, sort_keys=True)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def sliding_window_chunking(text, size=400, overlap=80):
    words = text.split()
    if len(words) <= size:
        return [text]

    chunks = []
    step = max(size - overlap, 1)

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + size])
        chunks.append(chunk)
        if i + size >= len(words):
            break

    return chunks


# ---------- TABLE FILTERING LOGIC ----------

def is_numeric(cell):
    if not cell:
        return False
    cell = cell.replace(",", "").replace("$", "").replace("(", "").replace(")", "")
    return cell.replace(".", "").isdigit()


def numeric_ratio(rows):
    total, numeric = 0, 0
    for row in rows:
        for cell in row:
            total += 1
            if is_numeric(cell):
                numeric += 1
    return numeric / max(total, 1)


def looks_like_real_table(headers, rows):
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    if numeric_ratio(rows) < 0.20:
        return False
    return True


# -------------------------
# CHUNK PROCESSING
# -------------------------

def process_and_save_chunks(content_list, doc_info, chunk_type="text"):
    final_chunks = []
    doc_name = doc_info['name']

    for idx, content in enumerate(content_list):

        enriched_content = f"Source Document: {doc_name}\nContent: {content}"

        uid = generate_chunk_uid(
            doc_name,
            chunk_type,
            doc_info.get('page_start'),
            doc_info.get('page_end'),
            idx,
            content
        )

        final_chunks.append({
            "doc_id": doc_info['id'],
            "chunk_uid": uid,
            "document": doc_name,
            "doc_type": doc_info['type'],
            "chunk_type": chunk_type,
            "chunk_index": idx,
            "page_start": doc_info.get('page_start'),
            "page_end": doc_info.get('page_end'),
            "section": doc_info.get('section', 'body'),
            "content": enriched_content,
            "source_ref": f"{doc_name}#page={doc_info.get('page_start', 0)}#idx={idx}"
        })

    return final_chunks


# -------------------------
# INGEST TXT
# -------------------------

def ingest_txt(path):
    doc_name = Path(path).name

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = clean_text(f.read())

    raw_chunks = sliding_window_chunking(text, MAX_TOKENS, OVERLAP_TOKENS)
    doc_info = {'name': doc_name, 'id': Path(path).stem, 'type': 'txt'}

    return process_and_save_chunks(raw_chunks, doc_info)


# -------------------------
# INGEST DOCX
# -------------------------

def ingest_docx(path):
    doc_name = Path(path).name

    try:
        doc = Document(path)
        full_text = clean_text("\n".join([p.text for p in doc.paragraphs]))
    except Exception as e:
        print(f"DOCX extraction failed: {e}")
        return []

    raw_chunks = sliding_window_chunking(full_text, MAX_TOKENS, OVERLAP_TOKENS)
    doc_info = {'name': doc_name, 'id': Path(path).stem, 'type': 'docx'}

    return process_and_save_chunks(raw_chunks, doc_info)


# -------------------------
# INGEST PDF (OPTIMIZED)
# -------------------------

def ingest_pdf(path):
    chunks = []
    doc_name = Path(path).name
    doc_id = Path(path).stem

    try:
        pdf = fitz.open(path)
    except Exception as e:
        print(f"PDF open failed: {e}")
        return []

    full_pdf_text = ""
    numeric_pages = []

    # -------- STEP 1: TEXT EXTRACTION + NUMERIC PAGE DETECTION --------
    for page_num, page in enumerate(pdf):
        try:
            text = page.get_text()
            full_pdf_text += f"\n--- Page {page_num + 1} ---\n{text}"

            digit_count = sum(c.isdigit() for c in text)
            if digit_count > NUMERIC_PAGE_THRESHOLD:
                numeric_pages.append(page_num + 1)

        except Exception as e:
            print(f"Page extraction failed on page {page_num+1}: {e}")
            continue

    # -------- STEP 2: TEXT CHUNKS --------
    raw_text_chunks = sliding_window_chunking(
        clean_text(full_pdf_text),
        MAX_TOKENS,
        OVERLAP_TOKENS
    )

    chunks.extend(
        process_and_save_chunks(
            raw_text_chunks,
            {'name': doc_name, 'id': doc_id, 'type': 'pdf'}
        )
    )

    # -------- STEP 3: TABLE EXTRACTION (ONLY ON NUMERIC PAGES) --------
    tables = []

    if numeric_pages:
        try:
            converter = DocumentConverter()
            result = converter.convert(path, page_numbers=numeric_pages)

            for page in result.pages:
                for block in getattr(page, "blocks", []):
                    if getattr(block, "type", "").lower() == "table":
                        rows = [[clean_text(c.text) for c in r.cells] for r in block.rows]

                        if looks_like_real_table([], rows):
                            tables.append({
                                "page": page.page_no + 1,
                                "content": rows[:MAX_TABLE_ROWS]
                            })

        except Exception as e:
            print("Docling failed, trying Camelot fallback:", e)

            # -------- STEP 4: CAMELot FALLBACK --------
            try:
                pages_str = ",".join(map(str, numeric_pages))
                camelot_tables = camelot.read_pdf(path, pages=pages_str)

                for table in camelot_tables:
                    df = table.df.values.tolist()

                    if looks_like_real_table([], df):
                        tables.append({
                            "page": 0,
                            "content": df[:MAX_TABLE_ROWS]
                        })

            except Exception as ce:
                print("Camelot fallback failed:", ce)

    # -------- STEP 5: TABLE CHUNKS --------
    for i, t in enumerate(tables):
        try:
            table_str = json.dumps(t['content'])
        except Exception:
            continue

        chunks.append({
            "doc_id": doc_id,
            "chunk_uid": f"{doc_id}_tbl_{i}",
            "document": doc_name,
            "doc_type": "pdf",
            "chunk_type": "table",
            "content": f"Table from {doc_name} (Page {t['page']}):\n{table_str}",
            "source_ref": f"{doc_name}#page={t['page']}#table={i}"
        })

    return chunks