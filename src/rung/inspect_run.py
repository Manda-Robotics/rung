"""Summarize the mock CLI's recorded grades without reading images or prompts."""

import argparse
import json
from pathlib import Path


def summarize(root: Path):
    provenance = json.loads((root / "provenance.json").read_text())
    if not isinstance(provenance, dict):
        raise ValueError("Invalid provenance")
    summaries = json.loads((root / "results.json").read_text())
    paths = sorted((root / "episodes").glob("*/result.json"))
    if not paths or not isinstance(summaries, list) or len(paths) != len(summaries):
        raise ValueError("Missing or inconsistent episode results. Use a fresh output directory.")
    episodes = []
    for path in paths:
        result = json.loads(path.read_text())
        if not isinstance(result, dict) or not any(
            result.get("success", "missing") is x for x in (True, False, None)
        ):
            raise ValueError("Invalid or missing grade")
        episodes.append(
            {
                k: result[k]
                for k in ("episode_id", "task", "policy", "end_reason", "success", "decisions")
            }
        )
    notes = provenance.get("notes") or {}
    return {
        "auth": notes.get("auth"),
        "transport": notes.get("transport"),
        "cost_basis": notes.get("cost_basis"),
        "interrupted": notes.get("interrupted", False),
        "schema_version": 1,
        "run_id": provenance["run_id"],
        "embodiment": provenance["embodiment"],
        "model": provenance["model"],
        "episodes": episodes,
        "succeeded": sum(row["success"] is True for row in episodes),
        "ungraded": sum(row["success"] is None for row in episodes),
    }


def main(argv):
    parser = argparse.ArgumentParser(prog="rung inspect", description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = summarize(args.run)
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"schema_version": 1, "code": "invalid_recording", "error": str(exc)}))
        return 2
    print(json.dumps(report, indent=None if args.json else 2))
    return 0
