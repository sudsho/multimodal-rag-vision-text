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
the top fused passages and up to four retrieved figures. LLaVA needs a GPU; on CPU the
stack falls back to a grounded **extractive** answer (it returns the top retrieved
caption/passage verbatim with the image it cites). See "quick start (runs offline)".

## quick start (runs offline)

No GPU, no downloads, no API keys. The smoke generates a tiny synthetic image corpus
(coloured-shape PNGs + captions), builds the FAISS multi-index (numpy fallback when
faiss is absent), and verifies text->image retrieval, image->text retrieval, and a
grounded extractive answer that cites the figure.

```bash
make smoke   # or: python scripts/smoke.py
```

real output:

```
== 1. generate synthetic corpus ==
   red_triangle.png       -> a red triangle centered on a white background
   green_circle.png       -> a green circle centered on a white background
   blue_square.png        -> a blue square centered on a white background
   yellow_star.png        -> a yellow star centered on a white background
   purple_pentagon.png    -> a purple pentagon centered on a white background
   orange_circle.png      -> a orange circle centered on a white background

== 2. build multi-index ==
   text/caption index : 6 rows (backend=numpy)
   clip image index   : 6 rows (backend=numpy)

== 3. text -> image query ==
   query   : 'a purple pentagon'
   top image hit : purple_pentagon.png
   query   : 'a blue square'
   top image hit : blue_square.png

== 4. image -> text query ==
   probe image : red_triangle.png
   matched caption : 'a red triangle centered on a white background'

== 5. grounded extractive answer ==
   answer      : a red triangle centered on a white background [red_triangle-8780010d67 p0] (see figure: red_triangle.png)
   cited image : red_triangle.png

== result ==
   OK: text->image, image->text, and grounded citation all verified offline
```

tests (also offline, same fallbacks):

```bash
python -m pytest -q
# 27 passed in 0.74s
```

### what runs on CPU vs what needs a GPU

| part | offline smoke (CPU, verified) | production |
| --- | --- | --- |
| text encoder | deterministic hashing bag-of-words | `sentence-transformers/all-MiniLM-L6-v2` |
| CLIP (image+text) | tiny colour/shape encoder in a shared space | `open_clip` ViT-B-32 (`laion2b_s34b_b79k`, ~600MB) |
| vector store | numpy brute-force inner product | FAISS `IndexFlatIP` |
| answer | grounded **extractive** (top caption + cited image) | `llava-1.5-7b-hf` generation (**needs a GPU**) |

The offline path is deterministic and needs zero network/weights, so the retrieval and
grounding logic can be exercised anywhere. The generative headline (fluent LLaVA answers
over real PDFs) still needs a GPU and the model weights. Backend selection is via env:

```bash
MMRAG_TEXT_BACKEND=auto|st|hash        # auto tries sentence-transformers, falls back to hash
MMRAG_CLIP_BACKEND=auto|open_clip|tiny # auto tries open_clip ViT-B-32, falls back to tiny
MMRAG_VLM_BACKEND=extractive|llava     # default extractive on CPU, llava on GPU
```

`auto` uses the real model when the library is installed and can load offline, otherwise
it quietly falls back. `scripts/smoke.py` pins the zero-download backends for determinism.

## stack

- python 3.12, pytorch 2.6, transformers 4.50
- open_clip 2.30 for CLIP, sentence-transformers 3.3 for prose
- FAISS for the vector store (one index per modality)
- FastAPI 0.116 gateway, Streamlit 1.40 chat ui
- pydantic v2 for request validation
- pypdf + pymupdf for ingest
- langchain 0.3 for the optional query-rewriter

## full stack (real models, downloads + GPU for generation)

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
