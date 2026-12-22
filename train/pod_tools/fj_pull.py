#!/usr/bin/env python3
"""
Pod-side: download Oblik token data from credential-free FileJump share links
and verify each file's sha256. Runs ON THE POD (no FileJump creds needed — the
public share token is embedded in each URL).

Expects the download manifest at /workspace/fj_download_manifest.json:
  { "<pod_target_path>": {"url": ..., "sha256": ..., "size": ...}, ... }

Uses curl -L (share /content 302-redirects to S3). Retries + resumes; verifies
sha256 after each download. Exits non-zero on any mismatch/missing.
"""
import json, os, sys, subprocess, hashlib

MANIFEST = "/workspace/fj_download_manifest.json"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    man = json.load(open(MANIFEST))
    failed = []
    for target, info in sorted(man.items()):
        url, want = info["url"], info["sha256"]
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + ".part"
        # -L follow redirect, -C - resume, --retry on transient failure
        rc = subprocess.run(["curl", "-sSL", "-C", "-", "--retry", "5", "--retry-delay", "5",
                             "--retry-all-errors", "-o", tmp, url]).returncode
        if rc != 0:
            print(f"[FAIL-dl] {target}: curl rc={rc}", flush=True); failed.append(target); continue
        got = sha256(tmp)
        if got != want:
            print(f"[FAIL-sha] {target}: {got[:12]} != {want[:12]}", flush=True)
            os.remove(tmp); failed.append(target); continue
        os.replace(tmp, target)
        print(f"[ok] {target} ({os.path.getsize(target)/1e6:.0f}MB)", flush=True)
    if failed:
        print("FAILED:", *failed, sep="\n  "); raise SystemExit(1)
    print("ALL_DOWNLOADED_VERIFIED", flush=True)

if __name__ == "__main__":
    main()