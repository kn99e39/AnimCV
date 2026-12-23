#!/usr/bin/env python3
"""W160 vislab70 runner: executes result/w160/remote/jobs.json (written by ``w160_local.py remote_prep``) on the host.

Every Blender call goes through /ssd/nd/animcv-w160/docker/drun.sh (Blender 5.1.0 container, RTX 3080 Ti only).
Phases: builds -> renders (each render directory converted to JPEG q92 afterwards) -> inspects -> export / re-import.
Each job is logged to srv/blender_jobs.jsonl; finished jobs are skipped on a re-run (idempotent).
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/ssd/nd/animcv-w160")
SRV = ROOT / "srv"
LOG = SRV / "blender_jobs.jsonl"


def host(p):
    return Path(str(p).replace("/work", str(ROOT), 1))


def done_marker(job):
    return host(job["log"]).with_suffix(".done")


def run(job):
    mk = done_marker(job)
    if mk.exists():
        return 0
    argv = [str(host(job["argv"][0]))] + job["argv"][1:]
    host(job["log"]).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, errors="replace")
    host(job["log"]).write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:])
    if r.returncode != 0:
        print("FAILED", job["mode"], job["log"], flush=True)
        return 1
    if job.get("jpeg_dir"):
        from PIL import Image
        d = host(job["jpeg_dir"])
        for p in sorted(d.glob("*.png")):
            Image.open(p).convert("RGB").save(p.with_suffix(".jpg"), quality=92)
            p.unlink()
    sec = time.time() - t0
    with open(LOG, "a") as f:
        f.write(json.dumps({"mode": job["mode"], "seconds": sec, "log": job["log"], "frames": job.get("frames"),
                            "host": "vislab70", "gpu": "RTX 3080 Ti (index 1)"}) + "\n")
    mk.write_text("ok")
    print("done", job["mode"], job["log"], round(sec, 1), flush=True)
    return 0


def seq(jobs):
    for j in jobs:
        if run(j):
            return 1
    return 0


def main():
    jobs = json.loads((SRV / "remote" / "jobs.json").read_text())
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    for phase, items, fn, w in (("builds", jobs["builds"], run, workers), ("renders", jobs["renders"], run, workers),
                                ("inspects", jobs["inspects"], run, workers), ("exports", jobs["exports"], seq, 3)):
        with ThreadPoolExecutor(w) as ex:
            fails = sum(ex.map(fn, items))
        print("PHASE", phase, "jobs", len(items), "failed", fails, "elapsed", round(time.time() - t0), flush=True)
        if fails:
            print("STOP: failures in", phase, flush=True)
            sys.exit(1)
    print("ALL DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
