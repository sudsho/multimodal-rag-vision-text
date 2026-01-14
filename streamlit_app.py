"""streamlit chat ui. shows the grounded answer plus image previews."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import streamlit as st

API = os.getenv("MMRAG_API", "http://localhost:8000")

st.set_page_config(page_title="multimodal RAG", layout="wide")
st.title("multimodal RAG")
st.caption("ask a question over your indexed pdfs, slide decks, screenshots.")

with st.sidebar:
    st.header("upload")
    uploaded = st.file_uploader(
        "drop pdfs / images", type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True
    )
    if uploaded and st.button("index"):
        files = [("files", (f.name, f.getvalue())) for f in uploaded]
        with st.spinner("indexing..."):
            r = httpx.post(f"{API}/upload", files=files, timeout=600)
        st.success(r.json())

    st.divider()
    image_query = st.file_uploader("optional image for query", type=["png", "jpg", "jpeg"])
    top_k = st.slider("top_k", 2, 20, 8)


if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["text"])
        for img in turn.get("images", []):
            st.image(img, width=240)


q = st.chat_input("ask something")
if q:
    st.session_state.history.append({"role": "user", "text": q})

    payload = {"question": q, "top_k": top_k}
    if image_query is not None:
        tmp = Path("/tmp") / image_query.name
        tmp.write_bytes(image_query.getvalue())
        payload["image_path"] = str(tmp)

    with st.spinner("thinking..."):
        resp = httpx.post(f"{API}/ask", json=payload, timeout=600).json()

    images = [c["image_path"] for c in resp.get("citations", []) if c.get("image_path")]
    st.session_state.history.append(
        {"role": "assistant", "text": resp["answer"], "images": images[:4]}
    )
    st.rerun()
