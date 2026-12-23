#!/usr/bin/env python3
"""The knowledge packs' files (serve/engine/ple_pack_file.py) from the command line.

    tools/ple_pack.py table MODEL        the identity of the model's n-gram table, as a pack's manifest carries it (`table`)
    tools/ple_pack.py check MODEL FILE   whether a .plepatch or .pleo file can be used with the model, and what it holds
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.engine import lora_audit, ple_pack_file as ple     # noqa: E402


def main(argv) -> int:
    if len(argv) < 2 or (argv[0], len(argv)) not in (("table", 2), ("check", 3)):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    model = lora_audit.Pack(argv[1])
    try:
        table = ple.table_identity(model)
        if argv[0] == "table":
            print(json.dumps(table))
            return 0
        _, ids, rows, facts = ple.convert(argv[2], table, lambda ids: ple.stock_rows(model, ids))
    except ple.PackError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"digest": ple.digest(ids, rows), "rows": len(ids), **facts}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
