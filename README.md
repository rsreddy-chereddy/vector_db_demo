# vector_db_demo

Local demo: Chroma vector DB + SentenceTransformers embeddings.

Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ingest sample data

```bash
python ingest.py --source data --persist_dir .chromadb
```

Query

```bash
python query.py --query "travel tips" --persist_dir .chromadb
```

Notes

- Uses `all-MiniLM-L6-v2` from SentenceTransformers for embeddings.
- Data: put `.txt` files in the `data/` folder before running `ingest.py`.
- Re-running `ingest.py` updates existing documents (ids are the file paths), so results are not duplicated.
- Requires Chroma 0.5 or newer (`PersistentClient` API).
