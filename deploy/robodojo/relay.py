"""Run from the signed-in workstation against one trusted GPU host over SSH."""

import argparse
import json
import re
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from rung.adapters.robodojo.relay import answer
from rung.direct_profile import load_profile


def connection(host, config=None):
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("Use a trusted SSH alias")
    return [
        "ssh",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oConnectTimeout=10",
        *(["-F", str(config)] if config else []),
        "--",
        host,
    ]


def run(host, remote, profile, folder, timeout, calls, *, config=None, process=None):
    if not re.fullmatch(r"/[a-zA-Z0-9_/-]+", remote) or not re.fullmatch(r"[a-zA-Z0-9_.@-]+", host):
        raise ValueError("Use an absolute mailbox path and an SSH alias")
    if not 1 <= calls <= 12 or profile.auth != "subscription":
        raise ValueError("Expected a subscription profile and 1 to 12 calls")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    ssh = connection(host, config)
    deadline = time.monotonic() + timeout
    for turn in range(1, calls + 1):
        base = f"{remote}/{turn}"
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                return
            data = subprocess.check_output(
                [*ssh, f"if test -f {base}.request; then head -c 25165825 {base}.request; fi"],
                timeout=45,
            )
            if data:
                break
            time.sleep(2)
        else:
            raise TimeoutError("Episode relay expired")
        remaining = min(420, deadline - time.monotonic(), profile.timeout_s)
        if remaining <= 0:
            raise TimeoutError("No inference time left")
        try:
            result = answer(profile, folder, turn, data, remaining)
        finally:
            path = folder / f"{turn}.reply"
            if (
                path.exists()
                and json.loads(path.read_bytes()).get("digest") == sha256(data).hexdigest()
            ):
                subprocess.run(
                    [*ssh, f"umask 077; cat > {base}.partial && mv {base}.partial {base}.reply"],
                    input=path.read_bytes(),
                    timeout=30,
                    check=True,
                )
        if "error" in result:
            raise RuntimeError("Prior inference failed")
        print(profile.model, turn, result["digest"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("remote")
    parser.add_argument("profile", type=load_profile)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--calls", type=int, default=12)
    run(**vars(parser.parse_args()))
