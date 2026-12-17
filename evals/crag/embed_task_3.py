"""Chunk and embed the search results of every CRAG task 3 test.

Writes one file per test (<output-dir>/<interaction_id>.npz) so each test's
embeddings can be loaded and used independently, with no shared index.

Each .npz holds:
    embeddings  float32 (n_chunks, dim)
    texts       str     (n_chunks,)   chunk text
    page_idx    int32   (n_chunks,)   index into the record's search_results
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import openai
import trafilatura
from dotenv import load_dotenv
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

HERE = Path(__file__).parent
MAX_ATTEMPTS = 8


async def embed_record_with_retry(
    record: dict, splitter: SentenceSplitter, embed_model: OpenAILikeEmbedding
):
    # LlamaIndex's own retries give up after 60s; outlast longer server/LB blips.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await embed_record(record, splitter, embed_model)
        except openai.APIConnectionError as e:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = min(2**attempt, 10)
            print(
                f"{record['interaction_id']}: {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}), retrying in {delay}s"
            )
            await asyncio.sleep(delay)


async def embed_record(
    record: dict, splitter: SentenceSplitter, embed_model: OpenAILikeEmbedding
):
    docs = []
    for i, page in enumerate(record["search_results"]):
        text = trafilatura.extract(page.get("page_result") or "")
        if text:
            docs.append(Document(text=text, metadata={"page_idx": i}))

    nodes = splitter.get_nodes_from_documents(docs)
    texts = [n.get_content() for n in nodes]
    if not texts:
        return None
    embeddings = await embed_model.aget_text_embedding_batch(texts)
    return {
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "texts": np.asarray(texts),
        "page_idx": np.asarray([n.metadata["page_idx"] for n in nodes], dtype=np.int32),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path, default=HERE / "data" / "crag_task_3_dev_v4"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "data" / "crag_task_3_dev_v4_embeddings",
    )
    parser.add_argument("--model", default="nvidia/Nemotron-3.5-Embed-8B-BF16")
    parser.add_argument("--base-url", default="http://sobami1.acis.ufl.edu/embed/v1")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument(
        "--concurrency", type=int, default=2, help="concurrent HTTP requests"
    )
    parser.add_argument(
        "--limit", type=int, help="max tests to process (for trying things out)"
    )
    args = parser.parse_args()

    load_dotenv()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splitter = SentenceSplitter(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )
    embed_model = OpenAILikeEmbedding(
        model_name=args.model,
        api_base=args.base_url,
        api_key="unused",
        embed_batch_size=8,  # server limit per request
        num_workers=args.concurrency,
        # The server rejects the SDK's default base64 encoding.
        additional_kwargs={"encoding_format": "float"},
    )

    done = 0
    for path in sorted(args.input_dir.glob("*.jsonl")):
        # Lines are ~20 MB each, so stream rather than loading the file.
        with path.open(encoding="utf-8") as f:
            for line in f:
                if args.limit is not None and done >= args.limit:
                    return
                record = json.loads(line)
                out = args.output_dir / f"{record['interaction_id']}.npz"
                if out.exists():
                    continue
                result = await embed_record_with_retry(record, splitter, embed_model)
                if result is None:
                    print(
                        f"{path.name}: {record['interaction_id']} has no extractable text"
                    )
                    continue
                np.savez_compressed(out, **result)
                done += 1
                print(
                    f"{path.name}: {record['interaction_id']} -> {len(result['texts'])} chunks"
                )


if __name__ == "__main__":
    asyncio.run(main())
