#!/usr/bin/env python3
"""Convert the best Oblik checkpoint and push it to HuggingFace.

Runs pod-side, immediately after training completes, so the weights reach
durable storage without depending on the local machine or a human check-in.
This is the fix for the 2026-12-22 loss: weights stranded on an ephemeral pod
disk that RunPod reclaimed when the balance ran out.

Checkpoint selection (in order):
    1. ckpt-best.pt   (best held-out val loss — the release candidate)
    2. ckpt-last.pt   (symlink to the final numbered ckpt)
    3. highest-numbered ckpt-NNNNNNN.pt

Upload is retried with exponential backoff. On success a RELEASE_DONE flag is
written next to the checkpoint so the local watchdog can treat HF as the source
of truth and terminate the pod (saving money) once the model is safely up.

Token: read from $HF_TOKEN, else ~/.cache/huggingface/token. Use a fine-grained
token scoped to write-only on the target repo; revoke it after the release.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_to_hf import convert, verify  # noqa: E402

REPO_ID = "raihan-js/oblik"
MAX_UPLOAD_ATTEMPTS = 5


def load_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        return open(p).read().strip()
    sys.exit("ERROR: no HF token (set $HF_TOKEN or ~/.cache/huggingface/token)")


def pick_ckpt(out_dir: str) -> str:
    best = os.path.join(out_dir, "ckpt-best.pt")
    if os.path.exists(best):
        return best
    last = os.path.join(out_dir, "ckpt-last.pt")
    if os.path.exists(last):
        return last
    numbered = sorted(glob.glob(os.path.join(out_dir, "ckpt-[0-9]*.pt")))
    if numbered:
        return numbered[-1]
    sys.exit(f"ERROR: no checkpoint found in {out_dir}")


def upload(out_dir: str, token: str, repo_id: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    delay = 10.0
    for attempt in range(1, MAX_UPLOAD_ATTEMPTS + 1):
        try:
            url = api.upload_folder(
                repo_id=repo_id,
                folder_path=out_dir,
                commit_message="Oblik Phase-1 release: weights + tokenizer + model card",
                ignore_patterns=["*.pyc", "__pycache__/*"],
            )
            print(f"[release] upload OK (attempt {attempt}): {url}", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[release] upload attempt {attempt} failed: {e}", flush=True)
            if attempt == MAX_UPLOAD_ATTEMPTS:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 120.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out/phase1",
                    help="dir containing checkpoints")
    ap.add_argument("--release-dir", default="release/oblik",
                    help="where to assemble the HF-format release")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--no-upload", action="store_true",
                    help="convert + verify but skip the HF push (dry run)")
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tok_path = args.tokenizer or os.path.join(
        repo_root, "tokenizer", "oblik-tokenizer", "tokenizer.json")

    ckpt = pick_ckpt(args.out_dir)
    print(f"[release] using checkpoint: {ckpt}", flush=True)

    res = convert(ckpt, args.release_dir, tok_path)
    print(f"[release] converted: {json.dumps(res)}", flush=True)

    # The model card becomes the HF repo's README (the repo ships with a
    # placeholder README). Missing card is a warning, not a failure — the
    # weights are the critical payload, and the card can be re-uploaded later.
    card = os.path.join(repo_root, "MODEL_CARD.md")
    if os.path.exists(card):
        shutil.copy(card, os.path.join(args.release_dir, "README.md"))
        print("[release] MODEL_CARD.md -> README.md (HF repo front page)", flush=True)
    else:
        print("WARN: MODEL_CARD.md not found at repo root; HF README unchanged",
              file=sys.stderr)

    # Round-trip verification BEFORE upload — never push an unverified model.
    verify(args.release_dir)

    if args.no_upload:
        print("[release] --no-upload set; stopping after convert+verify", flush=True)
        return

    token = load_token()
    upload(args.release_dir, token, args.repo)

    # Flag: the local watchdog watches for this (and for the model on HF) so it
    # can terminate the pod once the weights are safely durable.
    flag = os.path.join(args.out_dir, "RELEASE_DONE")
    with open(flag, "w") as f:
        json.dump({"repo": args.repo, "step": res["step"],
                   "params_M": res["total_params_M"],
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    print(f"[release] wrote {flag}", flush=True)


if __name__ == "__main__":
    main()