#!/usr/bin/env python3
"""
Ingest text files into a local Chroma vector DB using SentenceTransformers embeddings.
Usage: python ingest.py --source data --persist_dir .chromadb
"""
import os
import argparse
import uuid

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def load_texts(source):
    texts = []
    metadatas = []
    ids = []
    for root, _, files in os.walk(source):
        for f in files:
            if f.lower().endswith('.txt'):
                path = os.path.join(root, f)
                with open(path, 'r', encoding='utf-8') as fh:
                    text = fh.read().strip()
                if not text:
                    continue
                texts.append(text)
                metadatas.append({"source": os.path.relpath(path)})
                ids.append(str(uuid.uuid4()))
    return texts, metadatas, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='data')
    parser.add_argument('--persist_dir', default='.chromadb')
    parser.add_argument('--collection', default='documents')
    args = parser.parse_args()

    texts, metadatas, ids = load_texts(args.source)
    if not texts:
        print(f"No text files found in {args.source}")
        return

    print(f"Embedding {len(texts)} documents with SentenceTransformers...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts, show_progress_bar=True)

    print(f"Connecting to Chroma (persist dir: {args.persist_dir})")
    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=args.persist_dir))
    collection = client.get_or_create_collection(name=args.collection)

    # Ensure embeddings are lists
    emb_list = embeddings.tolist() if hasattr(embeddings, 'tolist') else embeddings
    collection.add(documents=texts, metadatas=metadatas, ids=ids, embeddings=emb_list)
    client.persist()

    print(f"Added {len(texts)} documents to collection '{args.collection}' in {args.persist_dir}")


if __name__ == '__main__':
    main()
