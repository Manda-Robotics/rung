"""Offline discovery of public Direct routes. No model calls or robot connections."""

from __future__ import annotations

import argparse
import json
import os
import platform

from rung import __version__
from rung.backends.prices import PRICES
from rung.direct_profile import DIRECT_PROVIDERS, FAKE_MODEL, validate_direct_route

KEYS = {"openai": ("OPENAI_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
TARGETS = {
    "mock": ("tabletop", None),
    "robolab": ("droid", "6.0.1"),
    "robodojo": ("dual-arx-x5", "5.1"),
}


def credentials(provider):
    return any(os.environ.get(key, "").strip() for key in KEYS[provider])


def robots():
    return [
        {
            "env": env,
            "robot": robot,
            "isaac_sim": version,
            "guide": f"deploy/{env}/README.md" if version else "docs/quickstart.md",
        }
        for env, (robot, version) in TARGETS.items()
    ]


def models():
    ids = [FAKE_MODEL, *sorted(m for m in PRICES if m.startswith(tuple(DIRECT_PROVIDERS)))]
    return [
        {
            "model": model,
            "provider": validate_direct_route(model),
            "auth": "offline" if model == FAKE_MODEL else "api",
        }
        for model in ids
    ]


def plan(args):
    result = {
        "env": args.env,
        "model": args.model,
        "robot": args.robot,
        "auth": args.auth,
        "status": "blocked",
        "live_verified": False,
    }

    def block(code, message):
        return {**result, "code": code, "next": message}

    if args.env not in TARGETS:
        return block(
            "unsupported_environment",
            "Use rung robots to list simulated targets. Physical execution is unavailable.",
        )
    target = next(row for row in robots() if row["env"] == args.env)
    if args.robot and args.robot != target["robot"]:
        return block("robot_mismatch", f"{args.env} uses {target['robot']}. Check rung robots.")
    result.update(target)
    try:
        provider = validate_direct_route(args.model, args.vendor)
    except ValueError as exc:
        return block("unsupported_model", str(exc))
    result["provider"] = provider
    offline = provider == "fake"
    if offline and args.env == "robolab":
        return block("unsupported_model", "Use the RoboLab motion smoke in the deployment guide.")
    auth = "offline" if offline else "api"
    if args.auth and args.auth != auth:
        return block(
            "unsupported_auth", f"This Direct route requires {auth}. No fallback was selected."
        )
    result["auth"] = auth
    if not offline:
        result["credential_names"] = KEYS[provider]
        if not credentials(provider):
            return block(
                "missing_credential", f"Configure {KEYS[provider][0]} for authorized API use."
            )
    if args.env == "mock":
        result["argv"] = ["rung", "run", "--policy", "direct", "--model", args.model]
        result["status"] = "configured"
    else:
        result["status"] = "requires_host_validation"
        result["next"] = (
            "Check the deployment guide, host, model profile and calibration before launching."
        )
        if args.env == "robolab":
            result["next"] += " Supply a matching --direct-prices file."
    return result


def main(argv):
    command = argv[0]
    parser = argparse.ArgumentParser(prog=f"rung {command}", description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit compact versioned JSON")
    if command == "plan":
        parser.add_argument("--env", required=True, help="mock, robolab or robodojo")
        parser.add_argument("--robot", help="optional expected robot ID from rung robots")
        parser.add_argument("--model", required=True)
        parser.add_argument("--vendor")
        parser.add_argument("--auth", help="offline or api")
    args = parser.parse_args(argv[1:])
    report = {"schema_version": 1, "rung_version": __version__, "interface": "direct"}
    if command == "plan":
        report.update(plan(args))
    elif command == "doctor":
        report.update(
            python=platform.python_version(),
            credential_present={p: credentials(p) for p in KEYS},
            live_verified=False,
        )
    elif command == "models":
        report.update(models=models(), live_verified=False)
    else:
        report.update(robots=robots(), physical_execution=False)
    print(json.dumps(report, indent=None if args.json else 2))
    return 2 if report.get("status") == "blocked" else 0
