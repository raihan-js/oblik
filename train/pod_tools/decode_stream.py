#!/usr/bin/env python3
"""Pod-side decoder for files pushed via the RunPod exec API (see
train/runpod_push.py). The exec API carries text argv only, so pushed files
travel as base64(zstd(raw)). This reverses that and verifies the result.

Usage (on the pod):
    python3 decode_stream.py <file.b64> <out.bin>

Prints "<sha256> <size>" on success so the pusher can compare against the
local hash. Requires the `zstandard` package (pip install zstandard).
"""
import base64
import hashlib
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    b64_path, out_path = sys.argv[1], sys.argv[2]
    with open(b64_path, "rb") as f:
        raw = base64.b64decode(f.read())
    import zstandard  # after argv check: import cost is irrelevant, failure is clear

    h = hashlib.sha256()
    n = 0
    with open(out_path, "wb") as fo:
        with zstandard.ZstdDecompressor().stream_reader(
                __import__("io").BytesIO(raw)) as fr:
            while True:
                chunk = fr.read(1 << 22)
                if not chunk:
                    break
                fo.write(chunk)
                h.update(chunk)
                n += len(chunk)
    print(f"{h.hexdigest()} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())