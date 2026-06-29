"""
index_to_elasticsearch.py
--------------------------
Reads embeddings.json and bulk-indexes all records into Elasticsearch on Elastic Cloud.

Usage:
    python index_to_elasticsearch.py --embeddings embeddings.json --index image_embeddings

Credentials are loaded from a .env file:
    ES_HOST=https://your-deployment.es.us-central1.gcp.cloud.es.io:9243
    ES_API_KEY=your_api_key_here
"""

import json
import argparse
import os
from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers

load_dotenv()

ES_HOST    = os.getenv("ES_HOST")
ES_API_KEY = os.getenv("ES_API_KEY")
VECTOR_DIM = 512


def get_client() -> Elasticsearch:
    if not ES_HOST or not ES_API_KEY:
        raise ValueError("[!] ES_HOST and ES_API_KEY must be set in your .env file.")
    es = Elasticsearch(
        ES_HOST,
        api_key=ES_API_KEY,
        verify_certs=True,
        request_timeout=60
    )
    if not es.ping():
        raise ConnectionError(
            f"[!] Could not reach Elasticsearch at {ES_HOST}\n"
            "    Check your ES_HOST and ES_API_KEY values in .env"
        )
    print(f"[+] Connected to Elasticsearch at {ES_HOST}")
    return es


def create_index(es: Elasticsearch, index_name: str):
    mapping = {
        "mappings": {
            "properties": {
                "image_name": {"type": "keyword"},
                "image_path": {"type": "keyword"},
                "label":      {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                "embedding":  {
                    "type":       "dense_vector",
                    "dims":       VECTOR_DIM,
                    "index":      True,
                    "similarity": "cosine"
                }
            }
        }
    }
    if es.indices.exists(index=index_name):
        print(f"[*] Index '{index_name}' already exists — skipping creation.")
    else:
        es.indices.create(index=index_name, body=mapping)
        print(f"[+] Index '{index_name}' created.")


def bulk_index(es: Elasticsearch, index_name: str, records: list):
    def actions():
        for rec in records:
            yield {
                "_index": index_name,
                "_id":    rec["image_name"],
                "_source": {
                    "image_name": rec["image_name"],
                    "image_path": rec["image_path"],
                    "label":      rec["label"],
                    "embedding":  rec["embedding"]
                }
            }
    success, failed = helpers.bulk(es, actions(), raise_on_error=False, stats_only=True)
    print(f"[+] Indexed: {success} documents | Failed: {failed}")


def main(embeddings_path: str, index_name: str):
    es = get_client()
    print(f"[*] Loading embeddings from: {embeddings_path}")
    with open(embeddings_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"[*] {len(records)} records loaded.")
    create_index(es, index_name)
    bulk_index(es, index_name, records)
    print("[+] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default="embeddings.json")
    parser.add_argument("--index",      default="image_embeddings")
    args = parser.parse_args()
    main(args.embeddings, args.index)
