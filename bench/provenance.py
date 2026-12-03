"""Software versions and hardware, recorded into every benchmark's output.

The manuscript's version table is generated from these records rather than
typed by hand. PINNED holds the comparator versions fixed for the paper
(bench/environment.yml); a run against anything else still completes, but its
record carries "pin_mismatch" and a warning goes to stderr.
"""

import glob
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINNED = {
    "gypsum_dl": "2.0.0",
    "dimorphite_dl": "2.1.0",
    "molscrub": "0f8de09c7532d5b187c9376684196ab2c7755320",  # no releases: a commit
    "openbabel": "3.1.1",
}
PACKAGES = ["ligmint", "rdkit", "numpy", "dimorphite_dl", "gypsum_dl", "molscrub", "posebusters", "nvmolkit"]

# Runs inside the measured interpreter, so a tool's versions come from its own env.
# A git install reports its commit (PEP 610 direct_url.json) instead of a version.
_PROBE = """
import json, sys
from importlib.metadata import distribution
out = {"python": sys.version.split()[0]}
for p in sys.argv[1:]:
    try:
        d = distribution(p)
    except Exception:
        continue
    url = json.loads(d.read_text("direct_url.json") or "{}")
    out[p] = url["vcs_info"]["commit_id"] if "vcs_info" in url else d.version
print(json.dumps(out))
"""


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    except Exception:
        return None


def interpreter(exe):
    """Python behind a console script (its shebang), so versions come from the measured tool's env."""
    path = shutil.which(exe) or exe
    first = open(path).readline()
    return first[2:].strip() if first.startswith("#!") else None


def conda_version(exe, package):
    """Version of the conda package that installed `exe`, or None. Preferred over the
    banner: conda-forge Open Babel 3.1.1 still prints "Open Babel 3.1.0"."""
    prefix = os.path.dirname(os.path.dirname(os.path.realpath(shutil.which(exe) or exe)))
    hits = glob.glob(os.path.join(prefix, "conda-meta", f"{package}-[0-9]*.json"))
    return json.load(open(hits[0]))["version"] if hits else None


def binary_version(cmd):
    """First line of a binary's version banner, kept whole: smina's names a build
    date, not a version (`obabel -V` prints to stdout, smina to stderr)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    lines = (p.stdout + p.stderr).strip().splitlines()
    return lines[0].strip() if lines else None


def environment(python=None, binaries=None):
    """Package versions in `python`'s environment (default: this one), versions of
    external binaries given as {conda package name: version command}, ligmint's commit
    and the hardware."""
    env = json.loads(_sh([python or sys.executable, "-c", _PROBE] + PACKAGES) or "{}")
    for name, cmd in (binaries or {}).items():
        env[name] = conda_version(cmd[0], name) or binary_version(cmd)
    env.update(
        ligmint_commit=_sh(["git", "-C", ROOT, "rev-parse", "HEAD"]),
        ligmint_dirty=bool(_sh(["git", "-C", ROOT, "status", "--porcelain", "--", "ligmint"])),
        cpu=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None),
        logical_cpus=os.cpu_count(),
        gpu=_sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
    )
    # Whole-token match, so a banner like "Open Babel 3.1.1 -- Nov 30 2023" passes and 3.1.10 does not.
    off = {k: env[k] for k, v in PINNED.items() if k in env and v not in str(env[k]).split()}
    if off:
        env["pin_mismatch"] = off
        print(f"warning: not the pinned comparator versions {PINNED}: {off}", file=sys.stderr)
    return env


def log_header():
    """First line of a benchmark log, for scripts whose results are their stdout."""
    print("# environment " + json.dumps(environment()), flush=True)


if __name__ == "__main__":
    print(json.dumps(environment(binaries={"openbabel": [os.environ.get("OBABEL", "obabel"), "-V"]}), indent=1))
