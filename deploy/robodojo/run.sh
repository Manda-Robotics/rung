#!/bin/bash
# One RoboDojo episode with Rung.
#   run.sh TASK [scripted|direct] [ENV_CFG]
# direct reads RUNG_PROFILE (default configs/gemini-4-argon-robodojo.json) and the model key
# from the environment, e.g. GEMINI_API_KEY. Output: $RUNG_OUT (status.json, eval.log, Rung
# traces) and RoboDojo's own eval_result/ (the graded _result.json).
set -uo pipefail
task=${1:-general_pickup}; policy=${2:-scripted}; env_cfg=${3:-arx_x5_rung}
WORK=${WORK:-/workspace}
export RUNG_ROOT=${RUNG_ROOT:-$WORK/rung} RUNG_POLICY=$policy
export RUNG_OUT=${RUNG_OUT:-$WORK/out/robodojo-$task-$policy}
export RUNG_HORIZON_S=${RUNG_HORIZON_S:-8} RUNG_MAX_CALLS=${RUNG_MAX_CALLS:-12}
export EVAL_NUM=${EVAL_NUM:-1} OMNI_KIT_ACCEPT_EULA=Y
export ROBODOJO_RUN_ID=${ROBODOJO_RUN_ID:-rung-$(python -c 'import uuid; print(uuid.uuid4().hex)')}
mkdir -p "$RUNG_OUT" || exit 1
export RUNG_OUT=$(cd "$RUNG_OUT" && pwd)
marker=$(mktemp "$RUNG_OUT/.started.XXXXXXXX") || exit 1
trap 'rm -f "$marker"' EXIT
cd "$WORK/RoboDojo" || exit 1
source "$(conda info --base 2>/dev/null || echo /root/miniconda3)/etc/profile.d/conda.sh"
conda activate RoboDojo
# eval.sh BENCH TASK CKPT ENV_CFG ACTION_TYPE SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV
bash XPolicyLab/policy/Rung/eval.sh RoboDojo "$task" rung "$env_cfg" ee 0 0 0 RoboDojo RoboDojo \
  > "$RUNG_OUT/eval.log" 2>&1
code=$?
python - "$RUNG_OUT/status.json" "$code" "$marker" "$task" <<'PY'
import json, os, sys, time
from pathlib import Path
p, code, marker, task = sys.argv[1:]
p = Path(p)
start = Path(marker).stat().st_mtime_ns
s = json.loads(p.read_text()) if p.is_file() and p.stat().st_mtime_ns >= start else {}
run = os.environ["ROBODOJO_RUN_ID"]
root = Path("eval_result/RoboDojo") / task / "Rung"
grades = [g for g in root.rglob("_result.json")
          if g.parent.name == run and g.stat().st_mtime_ns >= start]
code = int(code)
try:
    if len(grades) != 1:
        raise ValueError(f"Expected one native grade for {run}, found {len(grades)}")
    grade = json.loads(grades[0].read_bytes())
    count = int(os.environ["EVAL_NUM"])
    details = grade["details"]
    if (count < 1 or grade["eval_time"] != count or len(details) != count or
            not all(isinstance(row["success"], bool) for row in details.values())):
        raise ValueError("Incomplete native grade")
    s["native_grade"] = str(grades[0].resolve())
    print(grades[0])
except (KeyError, ValueError, TypeError, OSError, AttributeError) as error:
    code = code or 1
    s["grade_error"] = str(error)
s.update(state="failed" if code else "complete", exit_code=code, t=time.time(), run_id=run)
p.write_text(json.dumps(s, indent=2))
print(f"EVAL_EXIT={code}")
sys.exit(code)
PY
