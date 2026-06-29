# Image Vector Search

Semantic image search using CLIP embeddings and Elasticsearch kNN.

## Setup

1. Install dependencies:
```bash
pip install torch transformers Pillow elasticsearch streamlit python-dotenv
```

2. Create a `.env` file in the project folder:
```
ES_HOST=https://your-deployment.es.us-central1.gcp.cloud.es.io:9243
ES_API_KEY=your_api_key_here
```

## Run Order

**Step 1 — Generate embeddings:**
```bash
python generate_embeddings.py --images_dir "D:/path/to/images" --output embeddings.json
```

**Step 2 — Index into Elasticsearch:**
```bash
python index_to_elasticsearch.py --embeddings embeddings.json --index image_embeddings
```

**Step 3 — Launch the UI:**
```bash
streamlit run app.py
```

Opens at http://localhost:8501 with two search modes:
- **Text Search** — type a description to find matching images
- **Image Search** — upload an image to find visually similar results

## Stack
- Model: `openai/clip-vit-base-patch32` (HuggingFace)
- Vector DB: Elasticsearch on Elastic Cloud (GCP)
- UI: Streamlit
