"""
app.py
------
Streamlit UI for image vector search using Elasticsearch kNN.
- Tab 1: Text-to-image search
- Tab 2: Image-to-image search (upload a query image)

Usage:
    streamlit run app.py

Credentials are loaded from a .env file:
    ES_HOST=https://your-deployment.es.us-central1.gcp.cloud.es.io:9243
    ES_API_KEY=your_api_key_here
"""

import os
import torch
import torch.nn.functional as F
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from transformers import CLIPProcessor, CLIPModel
from elasticsearch import Elasticsearch

load_dotenv()

ES_HOST    = os.getenv("ES_HOST")
ES_API_KEY = os.getenv("ES_API_KEY")
ES_INDEX   = "image_embeddings"
TOP_K      = 10
NUM_CANDS  = 100


# ── Cached resources ──────────────────────────────────────────────────────────

@st.cache_resource
def load_clip():
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor


@st.cache_resource
def get_es_client():
    if not ES_HOST or not ES_API_KEY:
        st.error("ES_HOST and ES_API_KEY must be set in your .env file.")
        st.stop()
    return Elasticsearch(
        ES_HOST,
        api_key=ES_API_KEY,
        verify_certs=True,
        request_timeout=30
    )


# ── Embedding functions ───────────────────────────────────────────────────────

def encode_text(query: str) -> list:
    model, processor = load_clip()
    inputs    = processor(text=[query], return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"]
    attn_mask = inputs["attention_mask"]
    with torch.no_grad():
        text_outputs = model.text_model(input_ids=input_ids, attention_mask=attn_mask)
        pooled       = text_outputs.pooler_output
        projected    = model.text_projection(pooled)
    return F.normalize(projected, p=2, dim=-1)[0].tolist()


def encode_image(pil_image: Image.Image) -> list:
    model, processor = load_clip()
    inputs       = processor(images=pil_image, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=pixel_values)
        pooled         = vision_outputs.pooler_output
        projected      = model.visual_projection(pooled)
    return F.normalize(projected, p=2, dim=-1)[0].tolist()


# ── ES kNN search ─────────────────────────────────────────────────────────────

def search_images(query_vector: list) -> list:
    es = get_es_client()
    resp = es.search(
        index=ES_INDEX,
        body={
            "knn": {
                "field":          "embedding",
                "query_vector":   query_vector,
                "k":              TOP_K,
                "num_candidates": NUM_CANDS
            },
            "_source": ["image_name", "image_path", "label"]
        }
    )
    return resp["hits"]["hits"]


# ── Shared result renderer ────────────────────────────────────────────────────

def render_results(hits: list):
    cols = st.columns(5)
    for i, hit in enumerate(hits):
        src   = hit["_source"]
        score = round(hit["_score"], 4)
        label = src.get("label", src["image_name"])
        path  = src["image_path"]
        with cols[i % 5]:
            try:
                img = Image.open(path)
                st.image(img, use_container_width=True)
            except Exception:
                st.warning(f"Image not found:\n`{path}`")
            st.caption(f"**{label}**  \n`score: {score}`")


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Image Search", layout="wide")
st.title("Image Vector Search")
st.caption("Powered by CLIP + Elasticsearch kNN on Elastic Cloud")

tab1, tab2 = st.tabs(["Text Search", "Image Search"])

with tab1:
    query = st.text_input(
        "Search images by description",
        placeholder="e.g. apple, yellow fruit, mixed fruits"
    )
    if query:
        with st.spinner("Encoding query and searching..."):
            try:
                hits = search_images(encode_text(query))
            except Exception as e:
                st.error(f"Search failed: {e}")
                st.stop()
        if not hits:
            st.warning("No results found. Try a different query.")
        else:
            st.success(f"{len(hits)} results for: **{query}**")
            render_results(hits)

with tab2:
    uploaded = st.file_uploader(
        "Upload an image to find similar ones",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded:
        query_img = Image.open(uploaded).convert("RGB")
        col_prev, col_space = st.columns([1, 3])
        with col_prev:
            st.image(query_img, caption="Query image", use_container_width=True)
        with st.spinner("Embedding image and searching..."):
            try:
                hits = search_images(encode_image(query_img))
            except Exception as e:
                st.error(f"Search failed: {e}")
                st.stop()
        if not hits:
            st.warning("No similar images found.")
        else:
            st.success(f"{len(hits)} similar images found")
            render_results(hits)
