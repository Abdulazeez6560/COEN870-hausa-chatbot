"""python -m src.ingest  -- index the whole handbook (PDF pages 15 onward)."""
import re
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from .config import *

if not Path(PDF_PATH).exists():
    raise FileNotFoundError(f"{PDF_PATH} not found. Download the official ABU PDF and place it there.")

clean = lambda t: re.sub(r"\s+", " ", t).strip()
chunks = []
for pdf_page, page in enumerate(PdfReader(PDF_PATH).pages, start=1):
    if pdf_page < FIRST_CONTENT_PDF_PAGE:
        continue
    text = clean(page.extract_text() or "")
    pos, n = 0, 0
    while pos < len(text):
        piece = text[pos:pos + CHUNK_SIZE].strip()
        if piece:
            chunks.append({"id": f"p{pdf_page}_c{n}", "text": piece, "pdf_page": pdf_page,
                           "printed_page": pdf_page - PRINTED_OFFSET})
        pos += CHUNK_SIZE - OVERLAP; n += 1

model = SentenceTransformer(EMBED_MODEL)
emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
client = chromadb.PersistentClient(path=DB_PATH)
try: client.delete_collection(COLLECTION)
except Exception: pass
col = client.create_collection(COLLECTION)
for i in range(0, len(chunks), 500):          # add in batches
    b = chunks[i:i + 500]
    col.add(ids=[c["id"] for c in b], documents=[c["text"] for c in b],
            embeddings=emb[i:i + 500].tolist(),
            metadatas=[{"pdf_page": c["pdf_page"], "printed_page": c["printed_page"],
                        "document": "ABU Handbook of Administrative Procedures", "document_year": "2024"} for c in b])
print(f"Indexed {len(chunks)} chunks from PDF pages {FIRST_CONTENT_PDF_PAGE} onward.")
