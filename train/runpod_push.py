#!/usr/bin/env python3
"""Push files to a RunPod pod through the exec API (no SSH, no open ports).

Why: SSH/PTY is throttled to ~55KB/s and corrupts binary rsync; the Jupyter
proxy 404s. The exec API (POST /v2/pods/{id}/exec) carries text argv — so
files travel as base64(zstd(file)), appended remotely with the `printf "%s"
"$@"` trick, verified per call, decoded pod-side by
train/pod_tools/decode_stream.py. Measured single-stream ~0.28MB/s; the
bottleneck is per-call overhead, so N parallel file streams scale ~linearly.

Exec API facts [verified against /v2/openapi.json 2026-12-21]:
  command: argv array 1-256 items, each <=4096 chars, no NULs; run directly,
  never through a shell (use ["sh","-c",...] for pipes/redirects).
  timeoutSeconds <= 25 (default 20); a still-running cmd returns timedOut.
  cwd must be absolute. stdout capped at 1MiB.

Usage:
  runpod_push.py setup --pod <id>
  runpod_push.py push  --pod <id> [--paths P ...] --parallel 4
      # P may be files or dirs; dirs walk recursively. Each file lands at
      # /workspace/<path-relative-to-repo-root>, zstd-compressed + verified.
  runpod_push.py push-secret --pod <id> --file <local> --remote <rel-path>
      # Push a file from OUTSIDE the repo (e.g. the FileJump share-URL
      # manifest with bearer tokens) to /workspace/<rel-path>. Never commit.
  runpod_push.py exec --pod <id> --cmd '<shell command>'
      # Run one shell command on the pod. RunPod caps timeoutSeconds at 25,
      # so long jobs must detach pod-side (setsid nohup ... &) and be polled
      # with follow-up exec calls.

State (resume across wifi drops/reboots): ~/.config/opencode/oblik-runpod/
push_state.json — per file: sha256, confirmed batch count. Batches are
deterministic (4000-char base64 elements, 200/call), so a resume truncates
the remote .b64 to the last confirmed batch boundary and re-sends from there.

The API key is read from ~/.config/runpod/api_key and NEVER printed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
KEY_FILE = os.path.expanduser("~/.config/runpod/api_key")
STATE_DIR = os.path.expanduser("~/.config/opencode/oblik-runpod")
STATE_FILE = os.path.join(STATE_DIR, "push_state.json")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE_ROOT = "/workspace"

ELEM_CHARS = 4000          # < 4096 limit, margin for JSON escaping
BATCH_ELEMS = 200          # ~800KB per call; keeps well under timeoutSeconds
MAX_RETRIES = 4


def load_key() -> str:
    if not os.access(KEY_FILE, os.R_OK):
        sys.exit(f"ERROR: missing API key at {KEY_FILE}")
    with open(KEY_FILE) as f:
        return f.read().strip()


KEY = load_key()


def exec_call(pod_id: str, argv: list[str], timeout: int = 25,
              cwd: str | None = None) -> dict:
    """One POST /v2/pods/{id}/exec. Returns the result dict; raises on
    transport/HTTP errors after retries. 429/5xx get exponential backoff."""
    body: dict = {"command": argv, "timeoutSeconds": timeout}
    if cwd:
        body["cwd"] = cwd
    data = json.dumps(body).encode()
    delay = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(
            f"{API}/pods/{pod_id}/exec", data=data, method="POST",
            headers={"Authorization": f"Bearer {KEY}",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout + 30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            payload = e.read().decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                print(f"    HTTP {e.code}, retry {attempt}/{MAX_RETRIES} "
                      f"after {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay *= 2
                continue
            sys.exit(f"ERROR: exec HTTP {e.code}: {payload[:400]}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            if attempt < MAX_RETRIES:
                print(f"    {type(e).__name__}: {e}, retry {attempt}/"
                      f"{MAX_RETRIES} after {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay *= 2
                continue
            sys.exit(f"ERROR: exec failed after {MAX_RETRIES} retries: {e}")
    sys.exit("unreachable")


def remote_run(pod_id: str, script: str, timeout: int = 25) -> dict:
    res = exec_call(pod_id, ["sh", "-c", script], timeout=timeout)
    if res.get("exitCode") != 0 or res.get("timedOut"):
        sys.exit(f"ERROR: remote command failed: {json.dumps(res)[:500]}")
    return res


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(state: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE_FILE)


def zstd_path(src: str, cache: str) -> str:
    """zstd -12 into cache dir, keyed by content hash. ~66% on uint32 token
    shards (2026-12-21 measurement: 80MB -> 26MB)."""
    h = sha256_file(src)
    dst = os.path.join(cache, h + ".zst")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(cache, exist_ok=True)
    part = dst + ".part"
    subprocess.run(["zstd", "-12", "-q", "-f", "-o", part, src], check=True)
    os.replace(part, dst)
    return dst


def batch_sizes(n_elems: int) -> list[int]:
    """Deterministic element counts per batch (last batch may be short)."""
    out = []
    i = 0
    while i < n_elems:
        k = min(BATCH_ELEMS, n_elems - i)
        out.append(k)
        i += k
    return out


def push_one(pod_id: str, local: str, state: dict, cache: str,
             quiet: bool = False, remote_rel: str | None = None) -> None:
    # remote_rel lets callers push files that live OUTSIDE the repo (e.g. the
    # share-URL manifest, which holds bearer tokens and must never be committed).
    # It is used verbatim as the path under REMOTE_ROOT and as the state key.
    if remote_rel is not None:
        rel = remote_rel
    else:
        rel = os.path.relpath(local, REPO_ROOT)
        if rel.startswith(".."):
            sys.exit(f"ERROR: {local} is outside the repo root {REPO_ROOT}")
    remote_bin = f"{REMOTE_ROOT}/{rel}"
    remote_b64 = remote_bin + ".b64"
    remote_dir = os.path.dirname(remote_bin)

    src_hash = sha256_file(local)
    zst = zstd_path(local, cache)
    with open(zst, "rb") as f:
        b64 = __import__("base64").b64encode(f.read()).decode()
    elems = [b64[i:i + ELEM_CHARS] for i in range(0, len(b64), ELEM_CHARS)]
    batches = batch_sizes(len(elems))
    # Exact cumulative remote .b64 size after each batch (final is short).
    expected, i = [], 0
    for k in batches:
        i += k
        expected.append(min(i * ELEM_CHARS, len(b64)))

    st = state.setdefault(rel, {"sha256": src_hash, "batches": 0})
    if st.get("sha256") != src_hash:
        st["batches"] = 0  # source changed: restart this file

    # Pod-awareness: resume state is keyed by path+sha but NOT by pod, and a
    # successful decode DELETES the remote .b64. Both break the truncate-below
    # resume trick, which then fabricates a zero-filled .b64 of the right length
    # and decodes to 0 bytes (the 2026-12-24 stage-6 failures). So treat the
    # pod as the source of truth:
    #   remote .bin sha == src  -> fully transferred & verified: stop here.
    #   remote .bin missing/diff -> full re-push from batch 0 (files here are
    #     small; a mid-transfer re-push is wasteful but always correct).
    res = remote_run(pod_id,
                     f"sha256sum '{remote_bin}' 2>/dev/null | cut -d' ' -f1")
    remote_sha = (res["stdout"].strip().splitlines() or [""])[-1].strip()
    if remote_sha == src_hash:
        st["sha256"] = src_hash
        st["batches"] = len(batches)
        st["done"] = True
        save_state(state)
        if not quiet:
            print(f"  {rel}: already on pod, verified", flush=True)
        return
    if st["batches"] > 0:
        st["batches"] = 0

    done = st["batches"]

    remote_run(pod_id, f"mkdir -p '{remote_dir}'")
    # Resume sanity: truncate remote to the last confirmed batch boundary.
    want = expected[done - 1] if done > 0 else 0
    res = remote_run(pod_id, f"stat -c %s '{remote_b64}' 2>/dev/null || echo 0")
    have = int(res["stdout"].strip().splitlines()[-1])
    if have != want:
        remote_run(pod_id, f"truncate -s {want} '{remote_b64}' 2>/dev/null || "
                           f"{{ rm -f '{remote_b64}'; }}")
        have = want

    t0 = time.time()
    bi = done
    retries = 0
    while bi < len(batches):
        chunk = elems[bi * BATCH_ELEMS:(bi + 1) * BATCH_ELEMS]
        argv = ["sh", "-c",
                f'printf "%s" "$@" >> \'{remote_b64}\' && '
                f"stat -c %s '{remote_b64}'",
                "sh", *chunk]
        res = exec_call(pod_id, argv)
        out = res.get("stdout", "").strip().splitlines()
        got = int(out[-1]) if out and out[-1].isdigit() else -1
        if got != expected[bi]:
            # Partial/failed append: roll back to the last good size, retry
            # the SAME batch (bounded, then give up on this file).
            retries += 1
            if retries > MAX_RETRIES:
                sys.exit(f"ERROR: batch {bi} of {rel} keeps mismatching "
                         f"({got} != {expected[bi]})")
            remote_run(pod_id, f"truncate -s {want} '{remote_b64}'")
            print(f"    {rel}: batch {bi} mismatch ({got} != {expected[bi]}), "
                  f"rolled back + retrying ({retries}/{MAX_RETRIES})", flush=True)
            time.sleep(2)
            continue
        st["batches"] = bi + 1
        save_state(state)
        want = expected[bi]
        retries = 0
        mb = want / 1e6
        rate = mb / max(time.time() - t0, 1e-6)
        if not quiet:
            print(f"  {rel}: batch {bi + 1}/{len(batches)} ({mb:.0f}MB, "
                  f"{rate:.2f}MB/s)", flush=True)
        bi += 1

    # Decode + verify pod-side.
    res = remote_run(
        pod_id,
        f"cd '{remote_dir}' && python3 '{REMOTE_ROOT}/train/pod_tools/"
        f"decode_stream.py' '{os.path.basename(remote_b64)}' "
        f"'{os.path.basename(remote_bin)}' && rm -f '{os.path.basename(remote_b64)}'",
        timeout=25)
    out = res["stdout"].strip()
    if not out:
        sys.exit(f"ERROR: {rel}: decoder produced no output — "
                 f"{REMOTE_ROOT}/{BOOTSTRAP_REL} missing/truncated on pod?")
    rsha, rsize = out.splitlines()[-1].split()
    if rsha != src_hash:
        sys.exit(f"ERROR: {rel} sha256 mismatch after decode: "
                 f"remote {rsha} != local {src_hash}")
    st["sha256"] = src_hash
    st["done"] = True
    save_state(state)
    if not quiet:
        print(f"  {rel}: DONE {int(rsize) / 1e6:.0f}MB verified", flush=True)


def collect_paths(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        ap = p if os.path.isabs(p) else os.path.join(os.getcwd(), p)
        if os.path.isdir(ap):
            for root, _, files in os.walk(ap):
                for fn in sorted(files):
                    if fn.endswith((".pyc", ".zst", ".b64")) or fn == ".DS_Store":
                        continue
                    out.append(os.path.join(root, fn))
        elif os.path.isfile(ap):
            out.append(ap)
        else:
            sys.exit(f"ERROR: no such path: {p}")
    return out


def cmd_setup(pod_id: str) -> None:
    print("setup: pip install pyyaml zstandard ...")
    res = exec_call(pod_id, ["sh", "-c",
                             "python3 -m pip install -q pyyaml zstandard "
                             "2>&1 | tail -1; echo pip-rc=$?"],
                    timeout=25)
    print("  ", res.get("stdout", "").strip() or res.get("stderr", "")[:200])
    print("setup: verifying environment ...")
    res = remote_run(pod_id,
                     "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; "
                     "df -h /workspace | tail -1; free -g | awk 'NR==2{print $7\"G avail RAM\"}'; "
                     "python3 -c 'import torch,numpy,yaml,zstandard;"
                     "print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available())'")
    print(res["stdout"])


BOOTSTRAP_REL = "train/pod_tools/decode_stream.py"


def bootstrap_pod(pod_id: str) -> None:
    """Push decode_stream.py itself via ONE inline call (raw base64, no zstd
    needed — the file is ~1.3KB). Every other file's verify step runs THIS
    script, so it must exist on the pod before any parallel push starts
    (2026-12-21: first push failed all 7 code files on this chicken-and-egg).
    Idempotent: overwrites with identical bytes if already present."""
    local = os.path.join(REPO_ROOT, BOOTSTRAP_REL)
    dest = f"{REMOTE_ROOT}/{BOOTSTRAP_REL}"
    with open(local, "rb") as f:
        raw = f.read()
    b64 = __import__("base64").b64encode(raw).decode()
    if len(b64) > 3800:  # argv element limit is 4096
        sys.exit(f"ERROR: bootstrap file too big for one inline call: "
                 f"{BOOTSTRAP_REL} ({len(b64)} b64 chars)")
    remote_run(pod_id, f"mkdir -p '{os.path.dirname(dest)}'")
    res = remote_run(pod_id,
                     f"printf '%s' '{b64}' | base64 -d > '{dest}' "
                     f"&& sha256sum '{dest}'")
    rsha = res["stdout"].strip().split()[0]
    lsha = sha256_file(local)
    if rsha != lsha:
        sys.exit(f"ERROR: bootstrap sha256 mismatch for {BOOTSTRAP_REL}: "
                 f"{rsha} != {lsha}")
    print(f"  bootstrap: {BOOTSTRAP_REL} verified ({rsha[:12]})", flush=True)


def cmd_push(pod_id: str, paths: list[str], parallel: int) -> None:
    files = collect_paths(paths)
    # Push code/config first (decode_stream.py must exist before data decodes).
    files.sort(key=lambda p: (0 if "/pod_tools/" in p or p.endswith((".py", ".yaml", ".json"))
                              else 1, p))
    state = load_state()
    cache = "/tmp/opencode/podpush_zst"
    # BOOTSTRAP_REL is excluded: bootstrap_pod() already pushed it inline, and
    # pushing it through the pool races — its decode step truncates the very
    # script other workers invoke for verification (2026-12-22: empty script
    # = silent exit 0 -> IndexError + deleted payloads on a 5-file push).
    # Pod-aware selection: push_state is keyed by path+sha but NOT by pod, so a
    # freshly deployed pod can be told "everything done" while its /workspace is
    # empty (2026-12-24: stage 5 skipped 4 files, stage 7 died on missing
    # fj_pull.py). Ask the pod for the real sha256 of every remote bin in ONE
    # exec call and re-queue anything missing or stale. The state file then only
    # serves intra-file batch resume; the pod is the source of truth.
    rels = {os.path.relpath(f, REPO_ROOT): f for f in files}
    script = "; ".join(f"sha256sum '{REMOTE_ROOT}/{r}' 2>/dev/null"
                       for r in sorted(rels))
    res = exec_call(pod_id, ["sh", "-c", script + "; true"], timeout=25)
    remote_sha = {}
    for line in res.get("stdout", "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            rp = parts[1].replace("\\ ", " ")  # sha256sum escapes spaces
            if rp.startswith(REMOTE_ROOT + "/"):
                remote_sha[rp[len(REMOTE_ROOT) + 1:]] = parts[0]
    todo = [f for f in files
            if remote_sha.get(os.path.relpath(f, REPO_ROOT))
            != sha256_file(f)
            and os.path.relpath(f, REPO_ROOT) != BOOTSTRAP_REL]
    print(f"push: {len(files)} files, {len(todo)} to send, parallel={parallel}")
    # Always bootstrap (idempotent, one inline call): the pool never pushes
    # BOOTSTRAP_REL, and every file's verify step needs it on the pod.
    bootstrap_pod(pod_id)
    for f in todo:
        print(f"  queued {os.path.relpath(f, REPO_ROOT)} "
              f"({os.path.getsize(f) / 1e6:.0f}MB)")
    errors = []
    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(push_one, pod_id, f, state, cache): f for f in todo}
        for fut in cf.as_completed(futs):
            try:
                fut.result()
            except SystemExit as e:
                errors.append(str(e))
                print(f"  FAILED {futs[fut]}: {e}", flush=True)
    if errors:
        sys.exit(f"ERROR: {len(errors)} file(s) failed; re-run to resume: "
                 + "; ".join(errors[:3]))
    print("push: ALL FILES VERIFIED")


def cmd_push_secret(pod_id: str, local: str, remote_rel: str) -> None:
    """Push one file (e.g. the FileJump share-URL manifest) to an explicit path
    under /workspace. The file may live outside the repo; it is NOT added to
    push_state resume tracking beyond its own key, so re-running re-verifies."""
    state = load_state()
    cache = os.path.join(STATE_DIR, "zstd_cache")
    push_one(pod_id, local, state, cache, remote_rel=remote_rel)


def cmd_exec(pod_id: str, command: str, timeout: int) -> None:
    """Run one shell command on the pod via the exec API and stream its output.
    RunPod caps timeoutSeconds at 25 — long jobs must detach pod-side
    (setsid nohup ... &) and be polled with follow-up exec calls."""
    if not command or not command.strip():
        sys.exit("ERROR: exec needs --cmd, e.g.: exec --pod ID --cmd 'ls -la'")
    res = exec_call(pod_id, ["sh", "-c", command], timeout=min(timeout, 25))
    out = res.get("stdout", "")
    err = res.get("stderr", "")
    if out:
        print(out, end="" if out.endswith("\n") else "\n")
    if err:
        print(err, end="" if err.endswith("\n") else "\n", file=sys.stderr)
    if res.get("timedOut"):
        sys.exit("ERROR: command hit the 25s exec cap (detach long jobs)")
    ec = res.get("exitCode")
    if ec not in (0, None):
        sys.exit(f"ERROR: remote exit code {ec}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["setup", "push", "push-secret", "exec"])
    ap.add_argument("--pod", required=True)
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--file", help="push-secret: local file to push")
    ap.add_argument("--remote", help="push-secret: path under /workspace")
    ap.add_argument("--timeout", type=int, default=25,
                    help="exec: timeoutSeconds (RunPod caps at 25)")
    ap.add_argument("--cmd", dest="exec_cmd",
                    help="exec: shell command string to run on the pod")
    args = ap.parse_args()
    if args.cmd == "setup":
        cmd_setup(args.pod)
    elif args.cmd == "push-secret":
        if not args.file or not args.remote:
            sys.exit("ERROR: push-secret needs --file and --remote")
        cmd_push_secret(args.pod, args.file, args.remote.lstrip("/"))
    elif args.cmd == "exec":
        cmd_exec(args.pod, args.exec_cmd or "", args.timeout)
    else:
        if not args.paths:
            sys.exit("ERROR: push needs --paths")
        cmd_push(args.pod, args.paths, args.parallel)


if __name__ == "__main__":
    main()