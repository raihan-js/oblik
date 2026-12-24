#!/usr/bin/env python3
"""Oblik Phase-1 pod watchdog (local side) — v3, systemd-service hardened.

Every 5 min, for pod $POD_ID:
   1. Pod gone (terminated/stopped)        -> exit.
   2. Balance < $0.25 ($0.05 once training complete, so the
      auto-release upload can't be cut off)  -> TERMINATE pod (hard budget stop).
   3. train.py not running (crashed)       -> TERMINATE pod (stop idle burn).
   4. No step progress for 3 polls (~15m)  -> notify (stall); do NOT auto-kill
                                              (balance floor is the backstop).
   5. Checkpoint milestone (every 200)     -> verify file + val eval landed.
   6. "training complete" seen             -> watch the pod-side release:
        - release SUCCESS on HF (raihan-js/oblik has model.safetensors)
          -> notify + TERMINATE pod (weights durable; stop the burn).
        - "RELEASE FAILED" in wrapper.log -> notify CRITICAL, keep pod alive
          (weights still on pod disk; human decides).
   7. Safety net: training complete but no release activity for 45 min
      -> notify CRITICAL (pod-side release may have died).

Runs as a systemd USER service (oblik-watchdog.service) so it survives
machine reboots and crashes automatically. Install: install_watchdog.sh.
"""
import json
import os
import subprocess
import time
import urllib.request

STATE_DIR = os.path.expanduser("~/.config/opencode/oblik-runpod")
LOG = os.path.join(STATE_DIR, "watchdog.log")
API = "https://api.runpod.io/v2"
HF_REPO = "raihan-js/oblik"
POLL_S = 300
BALANCE_FLOOR = 0.25   # USD; hard budget stop. Lowered 0.80->0.25 on 2026-12-24:
                       # measured ~$0.0042/step => 2300-step run ends ~$0.4-0.8, and
                       # the auto-release upload pushes below $0.80 mid-upload. A $0.25
                       # floor still gives ~15min before RunPod reclaims at $0 (>> the
                       # 5-min poll cadence), so the release always finishes.
CKPT_EVERY = 200
STALL_POLLS = 3
RELEASE_GRACE_S = 45 * 60  # no release activity this long after completion


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %z')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def notify(title: str, body: str, urgency: str = "normal") -> None:
    """Best-effort desktop notification."""
    try:
        subprocess.run(["notify-send", "-u", urgency, "-t", "15000",
                        title, body], timeout=10,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def load_key() -> str:
    with open(os.path.expanduser("~/.config/runpod/api_key")) as f:
        return f.read().strip()


KEY = load_key()
POD_ID = open(os.path.join(STATE_DIR, "pod_id")).read().strip()


def http_json(url: str, body: dict | None = None, method: str = "POST") -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def pod_state() -> str:
    try:
        d = http_json(f"{API}/pods/{POD_ID}", method="GET")
    except Exception as e:  # 404 = gone; transport blip = keep watching
        if "404" in str(e):
            return "TERMINATED"
        log(f"pod status fetch failed ({e}); keeping watch")
        return "UNKNOWN"
    return (d.get("desiredStatus") or d.get("status") or "UNKNOWN").upper()


def balance() -> float:
    # NOTE: RunPod GraphQL rejects GET-with-body (400) — must POST.
    last = None
    for _ in range(3):
        try:
            d = http_json("https://api.runpod.io/graphql",
                          {"query": "{ myself { clientBalance } }"})
            return float(d["data"]["myself"]["clientBalance"])
        except Exception as e:
            last = e
            time.sleep(5)
    raise last


def terminate(reason: str) -> None:
    log(f"TERMINATING pod {POD_ID}: {reason}")
    notify("Oblik watchdog", f"Terminated pod: {reason}", "critical")
    try:
        http_json(f"{API}/pods/{POD_ID}/action", {"action": "terminate"})
        log("terminate request sent")
    except Exception as e:
        log(f"terminate FAILED: {e}")


def exec_cmd(cmd: str) -> str:
    try:
        d = http_json(f"{API}/pods/{POD_ID}/exec",
                      {"command": ["sh", "-c", cmd], "timeoutSeconds": 20})
        return (d.get("stdout") or "") + (d.get("stderr") or "")
    except Exception as e:
        return f"<exec error: {e}>"


def hf_has_release() -> bool:
    """Is model.safetensors present in the HF repo? (anonymous HEAD)"""
    url = f"https://huggingface.co/api/models/{HF_REPO}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "oblik-watchdog"})
        with urllib.request.urlopen(req, timeout=30) as r:
            info = json.loads(r.read())
        return any(s.get("rfilename") == "model.safetensors"
                   for s in info.get("siblings", []))
    except Exception as e:
        log(f"HF check failed ({e}); treating as not-yet-up")
        return False


def main() -> None:
    log(f"watchdog v3 start: pod={POD_ID} floor=${BALANCE_FLOOR} poll={POLL_S}s")
    complete_logged = False
    complete_ts = 0.0
    release_failed_notified = False
    last_step = -1
    stall_count = 0
    last_ckpt_checked = 0
    while True:
        st = pod_state()
        if st in ("TERMINATED", "STOPPED", "EXITED"):
            log(f"pod state {st}; watchdog done")
            return
        try:
            bal = balance()
        except Exception as e:
            bal = None
            log(f"balance fetch failed after retries: {e}")
        # Floor exemption during release: after "training complete" the only
        # burn is convert+upload (~3-8 min, ~$0.10). A tail case where training
        # ends at ~$0.30 would otherwise trip the $0.25 floor mid-upload and
        # strand the weights. $0.05 (~3 min) + RunPod's own $0 reclaim bounds
        # the extra exposure to <=$0.20; pre-completion behavior is unchanged.
        eff_floor = 0.05 if complete_logged else BALANCE_FLOOR
        if bal is not None and bal < eff_floor:
            terminate(f"balance ${bal:.2f} < ${eff_floor:.2f}"
                      + (" (release phase)" if complete_logged else ""))
            return
        bal_s = f"${bal:.2f}" if bal is not None else "bal-unknown"

        # --- progress read ---
        tail = exec_cmd(
            'tail -1 /workspace/out/phase1/log.jsonl 2>/dev/null; '
            'grep -c "training complete" /workspace/logs/train_stdout.log 2>/dev/null')
        lines = [l for l in tail.strip().splitlines() if l.strip()]
        rec = lines[0] if lines else ""
        n_complete = lines[-1] if len(lines) > 1 else "0"

        step = None
        if rec.startswith("{"):
            try:
                r = json.loads(rec)
                step = int(r.get("step", -1))
                log(f"step {step} loss {r.get('loss', 0):.2f} "
                    f"tok/s {r.get('tokens_per_s')} "
                    f"elapsed {r.get('elapsed_s', 0) / 3600:.2f}h {bal_s}")
            except (json.JSONDecodeError, ValueError):
                log(f"trace: {rec[:160]}")
        else:
            log(f"no log record yet; {bal_s}")

        # --- stall detection ---
        if step is not None:
            if step == last_step:
                stall_count += 1
                if stall_count == STALL_POLLS:
                    msg = f"step stuck at {step} for ~{STALL_POLLS * POLL_S // 60}min"
                    log(f"STALL DETECTED: {msg}")
                    notify("Oblik STALL", msg + " — check pod logs/train_stdout.log",
                           "critical")
            else:
                stall_count = 0
            last_step = step

        # --- checkpoint milestone verification ---
        if step is not None:
            milestone = (step // CKPT_EVERY) * CKPT_EVERY
            if milestone >= CKPT_EVERY and milestone > last_ckpt_checked:
                last_ckpt_checked = milestone
                name = f"ckpt-{milestone:07d}.pt"
                out = exec_cmd(
                    f'ls -la /workspace/out/phase1/{name} 2>/dev/null | '
                    f'awk \'{{print $5}}\'; '
                    f'grep -F "[val] step {milestone}:" '
                    f'/workspace/logs/train_stdout.log '
                    f'2>/dev/null | tail -1')
                vlines = [l for l in out.strip().splitlines() if l.strip()]
                size_b = vlines[0] if vlines and vlines[0].isdigit() else "0"
                val_line = vlines[1] if len(vlines) > 1 else "(no val line yet)"
                if size_b != "0":
                    log(f"CKPT {milestone} OK: {name} {int(size_b) / 1e9:.2f}GB; "
                        f"{val_line}")
                    notify("Oblik checkpoint",
                           f"step {milestone} saved + evaluated: {val_line}")
                else:
                    log(f"CKPT ANOMALY: {name} missing at step {step}!")
                    notify("Oblik ANOMALY",
                           f"step {step} reached but {name} missing", "critical")

        # --- completion -> release watch (MUST precede crash detection) ---
        # train.py exits the instant it prints "training complete"; the wrapper
        # then converts+uploads for ~3-8 min with train.py gone. If the crash
        # check ran first, the first poll in that window would see n==0 +
        # healthy balance + complete_logged still False and TERMINATE
        # mid-upload — stranding the weights exactly like run #1 did. Setting
        # the flag on the same poll the marker is seen closes that race.
        n_c = n_complete.strip()
        if n_c.isdigit() and int(n_c) > 0 and not complete_logged:
            complete_logged = True
            complete_ts = time.time()
            log("TRAINING COMPLETE — pod-side release now converting/uploading "
                "to HF; watchdog will terminate once weights are durable")
            notify("Oblik training COMPLETE",
                   "Auto-release to HF in progress; pod terminates when weights are up",
                   "critical")

        # --- crash detection (bracket trick: no self-match against sh -c) ---
        out = exec_cmd('ps aux | grep -c "[t]rain.py"')
        n = out.strip().splitlines()[-1] if out.strip() else "0"
        if n.isdigit() and int(n) == 0 and bal is not None and bal > eff_floor \
                and not complete_logged:
            terminate("train.py not running (crashed?) with healthy balance")
            return

        if complete_logged:
            # Did the pod-side release fail?
            wr = exec_cmd(
                'grep -h "RELEASE SUCCESS\\|RELEASE FAILED\\|release.py exited" '
                '/workspace/logs/wrapper.log /workspace/logs/release.log 2>/dev/null '
                '| tail -3')
            if "RELEASE FAILED" in wr:
                if not release_failed_notified:
                    release_failed_notified = True
                    log(f"RELEASE FAILED on pod; weights STILL on pod disk. {wr}")
                    notify("Oblik RELEASE FAILED",
                           "Weights still on pod — do NOT terminate. Check in.",
                           "critical")
            elif "RELEASE SUCCESS" in wr:
                log("pod reports RELEASE SUCCESS; verifying HF has the model")
            elif hf_has_release():
                log(f"HF {HF_REPO} has model.safetensors — weights are durable")
                notify("Oblik RELEASED",
                       f"Weights are on HF ({HF_REPO}). Terminating pod.", "critical")
                terminate("release verified on HF; weights durable")
                return
            elif time.time() - complete_ts > RELEASE_GRACE_S:
                log("grace period elapsed; checking HF one final time")
                if hf_has_release():
                    notify("Oblik RELEASED (delayed check)",
                           f"Weights on HF ({HF_REPO}). Terminating pod.", "critical")
                    terminate("release verified on HF (delayed); weights durable")
                    return
                else:
                    log("training complete but NO release on HF after grace period")
                    notify("Oblik RELEASE STUCK",
                           "No model on HF 45min after training ended. Check pod.",
                           "critical")
                    complete_ts = time.time()  # re-arm grace
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()