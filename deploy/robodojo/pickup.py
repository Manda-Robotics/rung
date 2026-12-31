"""Run one native RoboDojo general_pickup on a prepared GPU via a local subscription."""

import argparse
import json
import subprocess
import sys
import time
import uuid
from hashlib import sha256
from pathlib import Path

from relay import connection, run

from rung.direct_profile import load_profile
from rung.preflight import PICKUP_PROFILES

ROOT = Path(__file__).resolve().parents[2]


def verdict(status, grade, job, replies):
    if (
        status.get("run_id") != job
        or status.get("state") != "complete"
        or status.get("exit_code") != 0
        or status.get("errors")
        or not replies
        or grade.get("eval_time") != 1
        or list(grade.get("details", {})) != ["0"]
    ):
        raise ValueError("Incomplete episode or missing policy evidence")
    row = grade["details"]["0"]
    if (
        type(row.get("success")) is not bool
        or grade.get("success_rate") != int(row["success"])
        or (row["success"] and row.get("score") != 1)
    ):
        raise ValueError("Inconsistent native grade")
    return row["success"]


def pickup(host, model, out, ssh_config=None):
    ssh = connection(host, ssh_config)
    name = f"configs/{PICKUP_PROFILES[model]}-robodojo.json"
    profile = load_profile(ROOT / name)
    if profile.model != model or profile.auth != "subscription":
        raise ValueError("Profile mismatch")
    digest = sha256((ROOT / name).read_bytes()).hexdigest()
    job = "pickup-" + uuid.uuid4().hex
    box = f"/workspace/relay-{job}"
    remote = f"/workspace/out/{job}"
    out.mkdir(mode=0o700, parents=True)
    (out / "run.json").write_text(json.dumps(dict(run_id=job, model=model, remote=remote)))
    print(f"Remote output {remote}", file=sys.stderr, flush=True)
    # No model credentials or user-controlled shell fragments travel over SSH.
    command = f"""set -eu
umask 077
cd /workspace/rung
echo '{digest}  {name}' | sha256sum -c -
test -f /workspace/RoboDojo/XPolicyLab/policy/Rung/model.py
mkdir -p /workspace/out
mkdir {remote}
export RUNG_PROFILE="$PWD/{name}" RUNG_RELAY_DIR={box} RUNG_OUT={remote}
export ROBODOJO_RUN_ID={job} EVAL_NUM=1 RUNG_MAX_CALLS=12
timeout 1200 bash deploy/robodojo/run.sh general_pickup direct
python - <<'END'
import json, pathlib, shutil
root = pathlib.Path("{remote}")
grade = pathlib.Path(json.loads((root / "status.json").read_bytes())["native_grade"])
assert grade.parent.name == "{job}" and grade.name == "_result.json"
shutil.copyfile(grade, root / "_result.json")
END"""
    start = time.monotonic()
    with (
        (out / "launch.log").open("wb") as log,
        subprocess.Popen(
            [*ssh, command], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
        ) as worker,
    ):
        try:
            run(host, box, profile, out, 1200, 12, config=ssh_config, process=worker)
            if worker.wait(timeout=max(1, start + 1250 - time.monotonic())):
                raise RuntimeError("Remote launch failed. Check launch.log and remote eval.log.")
        finally:
            if worker.poll() is None:
                worker.kill()
    records = []
    for filename in ("status.json", "_result.json"):
        data = subprocess.check_output([*ssh, f"cat {remote}/{filename}"], timeout=30)
        (out / filename).write_bytes(data)
        records.append(json.loads(data))
    replies = list(out.glob("*.reply"))
    for path in replies:
        reply = json.loads(path.read_bytes())
        if (
            reply["response"]["model"] != model
            or reply["digest"] != sha256(path.with_suffix(".request").read_bytes()).hexdigest()
        ):
            raise ValueError("Mismatched policy evidence")
    passed = verdict(*records, job, replies)
    return dict(run_id=job, model=model, calls=len(replies), success=passed, grade=records[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Trusted SSH alias with verified host key")
    parser.add_argument("--model", choices=PICKUP_PROFILES, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New local directory")
    parser.add_argument("--ssh-config", type=Path)
    try:
        result = pickup(**vars(parser.parse_args()))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError) as error:
        print(json.dumps({"error": str(error), "success": None}))
        sys.exit(2)
    print(json.dumps(result))
    sys.exit(0 if result["success"] else 1)
