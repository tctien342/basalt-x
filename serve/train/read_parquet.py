"""`python -I read_parquet.py IN OUT.jsonl MAX_ROWS`: the rows of a parquet file as JSON lines. Run by data.py in the
train venv, the one place pyarrow is installed; nothing else of the server is imported."""
import json
import sys

import pyarrow.parquet as pq


def main(source: str, out: str, limit: int) -> None:
    left = limit
    with open(out, "w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256):
            for row in batch.to_pylist()[:left]:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                left -= 1
            if left <= 0:
                return


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
