"""Run Phase 2 jobs on a free Kaggle GPU from this machine.

    python scripts/kaggle.py push-code                 # upload shoprl/ + configs + WebShop data (private dataset)
    python scripts/kaggle.py run JOB -- MODULE ARGS... # start a private GPU script running `python -m MODULE ARGS`
                                                       # (";;" between commands runs several in one job)
    python scripts/kaggle.py status JOB
    python scripts/kaggle.py fetch JOB DEST            # download the job's /kaggle/working/out to DEST

Resuming: pass --resume-from OTHER_JOB to `run`; that job's saved output is mounted read-only
inside the new one, and the module's own --resume flag decides what to load from it.

Everything is private to the account. Nothing here spends money; each run uses weekly GPU hours.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
DATASET_SLUG = "shoprl-code"
# Pinned to the versions the code was developed and tested with.
PIP = ["transformers==5.27.1", "peft==0.22.0", "accelerate", "thefuzz", "snowballstemmer", "pyyaml"]


def user() -> str:
    out = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "username" in line:
            return line.split(":")[-1].strip()
    raise SystemExit("could not read the Kaggle username (is the token set up?)")


def push_code() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        code = stage / "shoprl_code"
        shutil.copytree(ROOT / "shoprl", code / "shoprl", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "configs", code / "configs")
        shutil.copytree(ROOT / "third_party" / "webshop_data", code / "webshop_data")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        (code / "GIT_COMMIT").write_text(commit + ("-dirty" if dirty else ""))
        meta = {"title": "shoprl code", "id": f"{user()}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
        (stage / "dataset-metadata.json").write_text(json.dumps(meta))
        exists = subprocess.run([KAGGLE, "datasets", "status", meta["id"]], capture_output=True, text=True)
        if exists.returncode == 0 and "ready" in exists.stdout.lower():
            cmd = [KAGGLE, "datasets", "version", "-p", str(stage), "-m", commit[:10], "--dir-mode", "zip"]
        else:
            cmd = [KAGGLE, "datasets", "create", "-p", str(stage), "--dir-mode", "zip"]  # private by default
        subprocess.run(cmd, check=True)


RUNNER = r'''
import glob, os, subprocess, sys, zipfile
# Find the uploaded code: a folder holding GIT_COMMIT, or a zip Kaggle did not unpack.
for root, dirs, files in os.walk("/kaggle/input"):
    print("input:", root, files[:5], flush=True)
hits = glob.glob("/kaggle/input/**/GIT_COMMIT", recursive=True)
if hits:
    code = os.path.dirname(hits[0])
else:
    z = glob.glob("/kaggle/input/**/shoprl_code*.zip", recursive=True)[0]
    zipfile.ZipFile(z).extractall("/kaggle/working/code_src")
    code = os.path.dirname(glob.glob("/kaggle/working/code_src/**/GIT_COMMIT", recursive=True)[0])
print("code:", code, open(os.path.join(code, "GIT_COMMIT")).read(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PIP, check=True)
try:
    import spacy; spacy.load("en_core_web_sm")
except Exception:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
env = dict(os.environ, SHOPRL_WEBSHOP_DATA=os.path.join(code, "webshop_data"), PYTHONPATH=code,
           TOKENIZERS_PARALLELISM="false",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
os.makedirs("/kaggle/working/out", exist_ok=True)
resume = (glob.glob("/kaggle/input/**/out", recursive=True) or [""])[0]
args = [a.replace("{OUT}", "/kaggle/working/out").replace("{CODE}", code).replace("{RESUME}", resume) for a in ARGS]
# ";;" separates several commands run one after another in the same job.
cmds, cur = [], [MODULE]
for a in args:
    if a == ";;":
        cmds.append(cur); cur = []
    else:
        cur.append(a)
cmds.append(cur)
for c in cmds:
    print("$ python -m", " ".join(c), flush=True)
    proc = subprocess.run([sys.executable, "-u", "-m"] + c, env=env, cwd=code)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
'''


def run(job: str, module: str, args: list[str], resume_from: str | None, hours: float) -> None:
    u = user()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        script = f"PIP = {PIP!r}\nMODULE = {module!r}\nARGS = {args!r}\n" + RUNNER
        (d / "run.py").write_text(script)
        meta = {
            "id": f"{u}/{job}", "title": job, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [f"{u}/{DATASET_SLUG}"],
            "competition_sources": [], "kernel_sources": [f"{u}/{resume_from}"] if resume_from else [],
            "model_sources": [],
        }
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        subprocess.run([KAGGLE, "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4",
                        "-t", str(int(hours * 3600))], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push-code")
    r = sub.add_parser("run")
    r.add_argument("job")
    r.add_argument("--resume-from", default=None)
    r.add_argument("--hours", type=float, default=11.5, help="time limit for this run")
    r.add_argument("module")
    r.add_argument("args", nargs=argparse.REMAINDER)
    s = sub.add_parser("status")
    s.add_argument("job")
    f = sub.add_parser("fetch")
    f.add_argument("job")
    f.add_argument("dest")
    a = ap.parse_args()
    if a.cmd == "push-code":
        push_code()
    elif a.cmd == "run":
        run(a.job, a.module, [x for x in a.args if x != "--"], a.resume_from, a.hours)
    elif a.cmd == "status":
        subprocess.run([KAGGLE, "kernels", "status", f"{user()}/{a.job}"])
    elif a.cmd == "fetch":
        Path(a.dest).mkdir(parents=True, exist_ok=True)
        subprocess.run([KAGGLE, "kernels", "output", f"{user()}/{a.job}", "-p", a.dest, "-o"], check=True)


if __name__ == "__main__":
    sys.exit(main())
