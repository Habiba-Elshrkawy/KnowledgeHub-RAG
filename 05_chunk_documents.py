import re
import json
from pathlib import Path

import pandas as pd
import pyodbc
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =====================================
# 1. Database Connection
# =====================================

driver = [d for d in pyodbc.drivers() if "SQL Server" in d][-1]

connection_url = URL.create(
    "mssql+pyodbc",
    host=".",
    database="KnowledgeHubDB",
    query={
        "driver": driver,
        "trusted_connection": "yes",
        "TrustServerCertificate": "yes",
    },
)

engine = create_engine(connection_url, fast_executemany=False)


# =====================================
# 2. Read Documents from SQL Server
# =====================================

documents_df = pd.read_sql(
    "SELECT document_id, title, context FROM Documents",
    engine,
)

print("Documents loaded:", len(documents_df))


# =====================================
# 3. Clean Text
# =====================================

def clean_text(value: str) -> str:
    value = value.replace("\u00a0", " ")      # non-breaking space
    value = re.sub(r"\s+", " ", value)        # مسافات/أسطر زيادة
    return value.strip()

documents_df["clean_context"] = documents_df["context"].apply(clean_text)
documents_df["title"] = documents_df["title"].str.replace("_", " ", regex=False)


# =====================================
# 4. Split into Chunks (in memory)
# =====================================

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = []

for row in documents_df.itertuples(index=False):
    pieces = splitter.split_text(row.clean_context)

    for index, piece in enumerate(pieces):
        chunks.append({
            "chunk_id": f"{row.document_id}_{index}",
            "document_id": int(row.document_id),
            "title": row.title,
            "chunk_index": index,
            "text": piece,
        })

print("Total chunks:", len(chunks))


# =====================================
# 5. Statistics
# =====================================

chunks_df = pd.DataFrame(chunks)
chunks_df["length"] = chunks_df["text"].str.len()

print("\nChunks per document:")
print(chunks_df.groupby("document_id").size().describe())

print("\nChunk length:")
print(chunks_df["length"].describe())

print("\nSample chunk:")
print(chunks[0])


# =====================================
# 6. Save Chunks Locally (for Phase 3)
# =====================================

output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("\nSaved:", output_dir / "chunks.jsonl")


# =====================================
# 7. Log the Operation in SQL Server
# =====================================

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO IngestionLogs (operation, status, records_processed)
            VALUES (:operation, :status, :records_processed)
        """),
        {
            "operation": f"Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})",
            "status": "Success",
            "records_processed": len(chunks),
        },
    )

engine.dispose()
print("Chunking completed!")