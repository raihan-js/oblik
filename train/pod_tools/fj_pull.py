#!/usr/bin/env python3
"""
Pod-side: download Oblik token data from credential-free FileJump share links
and verify each file's sha256. Runs ON THE POD (no FileJump creds needed — the
public share token is embedded in each URL).

Expects the download manifest (default /workspace/fj_download_manifest.json,
overridable via argv[1] or $FJ_MANIFEST for local testing):
  { "<pod_target_path>": {"url": ..., "sha256": ..., "size": ...}, ... }

Uses curl -L (share /content 302-redirects to S3). Retries + resumes; verifies
sha256 after each download; skips files already present with a matching sha256
(idempotent — safe to re-run after a pod restart). Exits non-zero on any
mismatch/missing.
"""
import json, os, sys, subprocess, hashlib

MANIFEST = os.environ.get("FJ_MANIFEST", "/workspace/fj_download_manifest.json")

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
        # Idempotent: already downloaded + verified? skip.
        if os.path.exists(target) and sha256(target) == want:
            print(f"[skip] {target} (already verified)", flush=True)
            continue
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
    manifest_override = sys.argv[1] if len(sys.argv) > 1 else None
    if manifest_override:
        MANIFEST = manifest_override
    main()