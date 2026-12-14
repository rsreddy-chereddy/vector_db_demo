#!/usr/bin/env python3
"""
Query the local Chroma DB.
Usage: python query.py --query "your question" --persist_dir .chromadb
"""
import argparse

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', required=True)
    parser.add_argument('--persist_dir', default='.chromadb')
    parser.add_argument('--collection', default='documents')
    parser.add_argument('--n', type=int, default=3)
    args = parser.parse_args()

    model = SentenceTransformer('all-MiniLM-L6-v2')
    q_emb = model.encode([args.query]).tolist()

    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=args.persist_dir))
    collection = client.get_collection(name=args.collection)

    results = collection.query(query_embeddings=q_emb, n_results=args.n, include=['documents', 'metadatas', 'ids', 'distances'])
    docs = results.get('documents', [[]])[0]
    metas = results.get('metadatas', [[]])[0]
    ids = results.get('ids', [[]])[0]
    dists = results.get('distances', [[]])[0]

    if not docs:
        print('No results')
        return

    for i, (doc, meta, id_, dist) in enumerate(zip(docs, metas, ids, dists), 1):
        print(f"Result {i} (id={id_}, distance={dist}):")
        print(f"Source: {meta}")
        print(doc)
        print("---")


if __name__ == '__main__':
    main()
