# deploy notes

## minimum host

- 16 GB RAM if you stay on CPU and quantise LLaVA to 4-bit
- one GPU with at least 16 GB VRAM if you want full-precision LLaVA-7B
- a few GB free for the FAISS index plus extracted figures

## env vars

| var               | default               | what it does                                |
|-------------------|-----------------------|---------------------------------------------|
| `MMRAG_DATA_DIR`  | `data`                | where uploads land                          |
| `MMRAG_INDEX_DIR` | `data/index`          | faiss + meta storage                        |
| `MMRAG_CACHE_DIR` | `.cache`              | hf and torch caches                         |
| `MMRAG_DEVICE`    | `cpu`                 | `cuda` for GPU                              |
| `HOST` / `PORT`   | `0.0.0.0` / `8000`    | uvicorn bind                                |
| `MMRAG_API`       | `http://localhost:8000` | streamlit -> api address                  |

## scaling

- text and clip-image indexes can be sharded; the `MultiIndexStore` is dumb on purpose
  so swapping FAISS for qdrant / pgvector is a single class change.
- VLM is the bottleneck. for production move it behind a vllm/triton instance and
  call it via http instead of in-process.

## cold start

first request will trigger HF model downloads. pre-warm by running a dummy `/ask`
post-deploy.
