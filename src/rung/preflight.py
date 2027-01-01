"""Offline discovery of public Direct routes. No model calls or robot connections."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil

from rung import __version__
from rung.backends import subscription_rpc
from rung.backends.base import BackendError
from rung.backends.prices import PRICES
from rung.backends.subscription_rpc import CLIENTS
from rung.direct_profile import DIRECT_PROVIDERS, FAKE_MODEL, direct_auth, validate_direct_route

PICKUP_PROFILES = {
    "claude-opus-5": "claude",
    "gemini-helium-low": "gemini-subscription",
    "gpt-6-astra": "astra-subscription",
}


G1_MODELS = ("claude-opus-5", "gemini-helium-low", "gpt-6-astra")

KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}
TARGETS = {
    "mock": ("tabletop", None),
    "cleaningbench": ("g1", None),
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
            "guide": "docs/g1.md"
            if env == "cleaningbench"
            else (f"deploy/{env}/README.md" if version else "docs/quickstart.md"),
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
            "auth_modes": ["api", "subscription"]
            if model.startswith("claude-") or model.endswith("-astra")
            else [direct_auth(validate_direct_route(model), None)],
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
    if args.env == "cleaningbench":
        if args.auth != "subscription":
            return block("unsupported_auth", "G1 requires explicit --auth subscription.")
        if args.model not in G1_MODELS:
            return block("unsupported_model", "Select a G1 subscription model from docs/g1.md.")
    try:
        provider = validate_direct_route(args.model, args.vendor, auth=args.auth)
    except ValueError as exc:
        return block("unsupported_model", str(exc))
    result["provider"] = provider
    offline = provider == "fake"
    if offline and args.env == "robolab":
        return block("unsupported_model", "Use the RoboLab motion smoke in the deployment guide.")
    if provider == "anthropic" and args.env == "robolab":
        return block("unsupported_model", "This DROID launcher does not accept Claude Direct.")
    try:
        auth = direct_auth(provider, args.auth)
    except ValueError as exc:
        return block("unsupported_auth", str(exc))
    result["auth"] = auth
    if auth == "subscription":
        if args.env == "robolab":
            return block(
                "unsupported_auth",
                "The separate RoboLab launcher does not use this subscription adapter.",
            )
        client = CLIENTS[provider]
        if not shutil.which(client):
            return block(
                "missing_client",
                f"{client} is not on PATH. Run command -v {client} in your usual shell. "
                "If installed, keep its directory on PATH and retry this offline plan. "
                "Otherwise install the client. Planning does not require login.",
            )
        result["requires_login_check"] = True
        result["model_in_catalog"] = args.model in PRICES
        result["cost_basis"] = "cli_estimate" if provider == "anthropic" else "subscription_tokens"
    elif not offline:
        result["credential_names"] = KEYS[provider]
        if not credentials(provider):
            return block(
                "missing_credential", f"Configure {KEYS[provider][0]} for authorized API use."
            )
    if args.env == "mock":
        result["argv"] = [
            "rung",
            "run",
            "--policy",
            "direct",
            "--model",
            args.model,
            "--auth",
            auth,
        ]
        result["status"] = "configured"
    else:
        result["status"] = "requires_host_validation"
        result["next"] = (
            "Check the deployment guide, host, model profile and calibration before launching."
        )
        if args.env == "cleaningbench":
            result["argv"] = [
                "rung",
                "g1",
                "--model",
                args.model,
                "--auth",
                "subscription",
                "--task",
                "CB02",
                "--out",
                "runs/g1",
            ]
            result["next"] = (
                "Check login and quota, then use an authorized CleaningBench "
                "environment or append --host <trusted-ssh-alias>. See docs/g1.md."
            )
        if args.env == "robodojo" and auth == "subscription" and args.model in PICKUP_PROFILES:
            result["pickup"] = {
                "task": "general_pickup",
                "profile": f"configs/{PICKUP_PROFILES[args.model]}-robodojo.json",
                "from_checkout": [
                    "uv",
                    "run",
                    "--locked",
                    "python",
                    "deploy/robodojo/pickup.py",
                    "--model",
                    args.model,
                    "--host",
                    "<ssh-alias>",
                    "--out",
                    "<new-directory>",
                ],
                "grade": "_result.json",
            }
            result["next"] = (
                "Use a prepared Linux NVIDIA host with the same checkout at /workspace/rung. "
                "Verify SSH, local subscription access and quota before running pickup."
            )
        if args.env == "robolab":
            result["next"] += " Supply a matching --direct-prices file."
    return result


def main(argv):
    command = argv[0]
    parser = argparse.ArgumentParser(prog=f"rung {command}", description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit compact versioned JSON")
    if command == "models":
        parser.add_argument(
            "--subscription",
            choices=("gemini", "astra"),
            help="Query the signed-in client catalog, without inference",
        )
    if command == "doctor":
        parser.add_argument(
            "--check-claude",
            action="store_true",
            help="Check local Claude Code login metadata, without inference",
        )
    if command == "plan":
        parser.add_argument("--env", required=True, help="mock, robolab, robodojo or cleaningbench")
        parser.add_argument("--robot", help="optional expected robot ID from rung robots")
        parser.add_argument("--model", required=True)
        parser.add_argument("--vendor")
        parser.add_argument("--auth", help="offline, api or subscription")
    args = parser.parse_args(argv[1:])
    report = {"schema_version": 1, "rung_version": __version__, "interface": "direct"}
    if command == "plan":
        report.update(plan(args))
    elif command == "doctor":
        if args.check_claude:
            from rung.backends.claude_code import check_subscription

            try:
                report["claude_code"] = check_subscription()
            except BackendError as exc:
                report.update(status="blocked", code="login_required", next=str(exc))
        report.update(
            python=platform.python_version(),
            installed_clients={cli: bool(shutil.which(cli)) for cli in CLIENTS.values()},
            credential_present={p: credentials(p) for p in KEYS},
            live_verified=False,
        )
    elif command == "models" and args.subscription:
        provider = "gemini" if args.subscription == "gemini" else "openai"
        report.update(provider=provider, live_verified=False, auth="subscription")
        try:
            with subscription_rpc.client(provider, 20) as rpc:
                ids = (
                    subscription_rpc.gemini(rpc, None, None)
                    if provider == "gemini"
                    else subscription_rpc.astra(rpc, None, None, None)
                )
            supported = []
            for model in ids:
                try:
                    validate_direct_route(model, provider, auth="subscription")
                except ValueError:
                    continue
                supported.append({"model": model, "auth": "subscription", "provider": provider})
            if not supported:
                raise BackendError("No matching subscription models")
            report.update(models=supported)
        except (BackendError, OSError, ValueError, TypeError, KeyError, AttributeError):
            report.update(
                status="blocked",
                code="catalog_unavailable",
                next=f"Check {CLIENTS[provider]} login, version and model availability.",
            )
    elif command == "models":
        report.update(models=models(), live_verified=False)
    else:
        report.update(robots=robots(), physical_execution=False)
    print(json.dumps(report, indent=None if args.json else 2))
    return 2 if report.get("status") == "blocked" else 0
