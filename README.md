# multimodal-rag-vision-text

multi-modal retrieval augmented generation over a corpus that mixes text and images.
the typical input is a folder of pdfs (research papers, slide decks, scanned reports),
plus loose screenshots and figures. the typical output is a grounded answer that cites
both passages and the figures it relied on.

## why

most rag stacks treat a pdf as a text blob. that loses every chart, table snapshot,
and architecture diagram, which is often where the actual answer lives. this project
keeps images as first-class citizens.

## how it works

```
pdf / image folder
        |
        v
+-----------------+   text chunks  +----------------+
|     ingest      | -------------> | sentence-trans |--+
| pypdf + pymupdf |                |  (text index)  |  |
+-----------------+   image crops  +----------------+  |   FAISS multi-index
        |        \-------------\                       |
        v                       v                      v
                          +-----------+         +-------------+
                          |   CLIP    |-------->|  retrieve   | <-- text + optional image query
                          | image+txt |         | (RRF fuse)  |
                          +-----------+         +-------------+
                                                       |
                                                       v
                                                  +---------+
                                                  |  LLaVA  |
                                                  |  (VQA)  |
                                                  +---------+
                                                       |
                                                       v
                                              grounded answer + cites
```

three retrieval modes are fused with reciprocal rank fusion:

1. **text-text** via `sentence-transformers/all-MiniLM-L6-v2`
2. **image-text** via CLIP text encoder against image index
3. **text-image** when the user pastes an image with their question

an LLaVA-style VLM (`llava-hf/llava-1.5-7b-hf`) generates the final answer, looking at
the top fused passages and up to four retrieved figures.

## stack

- python 3.12, pytorch 2.6, transformers 4.50
- open_clip 2.30 for CLIP, sentence-transformers 3.3 for prose
- FAISS for the vector store (one index per modality)
- FastAPI 0.116 gateway, Streamlit 1.40 chat ui
- pydantic v2 for request validation
- pypdf + pymupdf for ingest
- langchain 0.3 for the optional query-rewriter

## quickstart

```bash
pip install -r requirements.txt

# build the index from a folder of mixed pdfs/images
python scripts/build_index.py --src data/raw --out data/index

# launch the api
python serve.py        # -> http://localhost:8000

# in another terminal, the streamlit chat ui
streamlit run streamlit_app.py
```

## endpoints

- `POST /upload`  - multi-file upload, builds/refreshes the index
- `POST /search`  - retrieve only, no generation
- `POST /ask`     - full retrieval + grounded VQA
- `GET  /health`  - liveness

## evals

three eval sets live under `evals/datasets/`:

- `slidedecks.jsonl` - investor-deck-style slide retrieval
- `papers_with_figures.jsonl` - academic papers with figure references
- `screenshots_ui.jsonl` - product screenshots / ui flows

```bash
python scripts/run_evals.py
```

reports recall@5, recall@10, and MRR per set.

## docker

```bash
docker compose up --build
```

## license

MIT. see `LICENSE`.
