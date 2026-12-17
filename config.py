EMBED_MODEL = "BAAI/bge-m3"                 # dense retrieval (multilingual)
RERANK_MODEL = "BAAI/bge-reranker-base"     # cross-encoder
DB_PATH = "chroma_db"
COLLECTION = "abu_admin_handbook"
PDF_PATH = "data/raw/ABU_Handbook.pdf"
FIRST_CONTENT_PDF_PAGE = 15                 # PDF pages 1-14 are front matter / contents
PRINTED_OFFSET = 14                         # printed page = PDF page - 14
CHUNK_SIZE, OVERLAP = 1000, 150             # characters
