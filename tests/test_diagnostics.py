"""Regression coverage for trace inspection and evidence classification."""

import json

from rung.diagnostics import error_family, inspect_episode


def test_trace_does_not_join_environments_or_fabricate_after_rgb(tmp_path):
    events = [
        {"kind": "decision", "env_id": 0, "payload": {"index": 1, "decision_kind": "move"}},
        {"kind": "decision", "env_id": 1, "payload": {"index": 2, "decision_kind": "done"}},
        {"kind": "execution", "env_id": 0, "payload": {"outcome": "blocked", "residual_m": 0.1}},
        {"kind": "execution", "env_id": 0, "payload": {"outcome": "blocked", "servo": True}},
        {"kind": "policy_end", "payload": {}},
    ]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n{bad\nnull\n")
    (tmp_path / "result.json").write_text(json.dumps({"success": False}))
    (tmp_path / "obs_0000_scene.png").touch()
    report = inspect_episode(tmp_path)
    assert report["terminal_error_family"] is None
    assert report["decision_count"] == 2
    assert report["turns"][0]["execution_outcomes"] == ["blocked"]
    assert report["turns"][1]["execution_outcomes"] == []
    assert report["turns"][0]["before_rgb"] == ["obs_0000_scene.png"]
    assert report["turns"][0]["after_rgb"] == []
    assert (
        report["turns"][1]["findings"][0]["kind"]
        == "completion_claim_disagrees_with_native_outcome"
    )
    assert report["malformed_trace_lines"] == [6, 7]
    assert report["incomplete_trace"]
    assert report["purpose"] == "researcher_only_not_policy_input"


def test_retries_use_current_observation_without_replaying_the_previous_move(tmp_path):
    move = {"kind": "decision", "payload": {"index": 1, "decision_kind": "move_relative"}}
    failed = {"kind": "decision", "payload": {"index": 1, "error": "Invalid response"}}
    events = [move, failed, failed, {"kind": "episode_end", "payload": {"decisions": 1}}]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "obs_0000_scene.png").touch()
    (tmp_path / "obs_0001_scene.png").touch()

    report = inspect_episode(tmp_path)
    assert report["decision_count"] == 1
    assert report["event_counts"]["decision"] == 3
    accepted, first, second = report["turns"]
    assert accepted["before_rgb"] == ["obs_0000_scene.png"]
    assert accepted["after_rgb"] == ["obs_0001_scene.png"]
    for turn in (first, second):
        assert turn["evidence_lines"] == [turn["trace_line"]]
        assert turn["before_rgb"] == accepted["after_rgb"]
        assert turn["after_rgb"] == []
        assert turn["findings"][0]["kind"] == "decision_error"
    assert report["repeated_failure_signatures"] == [{"reason": "Invalid response", "count": 2}]


def test_run_indexes_frames_relative_to_their_own_episode(tmp_path):
    events = [
        {"episode": "a", "kind": "decision", "payload": {"index": 0, "error": "No call"}},
        {"episode": "b", "kind": "decision", "payload": {"index": 1, "decision_kind": "move"}},
        {"episode": "a", "kind": "decision", "payload": {"index": 1, "decision_kind": "done"}},
        {"episode": "missing", "kind": "decision", "payload": {"index": 0, "error": "No call"}},
    ]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, events)))
    for episode in ("a", "b"):
        folder = tmp_path / "episodes" / episode
        folder.mkdir(parents=True)
        (folder / "obs_0000_scene.png").touch()
    (tmp_path / "episodes/b/obs_0001_wrist.png").touch()
    (tmp_path / "obs_0000_other.png").touch()

    failed, move, done, missing = inspect_episode(tmp_path)["turns"]
    assert failed["before_rgb"] == done["before_rgb"] == ["episodes/a/obs_0000_scene.png"]
    assert failed["after_rgb"] == done["after_rgb"] == []
    assert move["before_rgb"] == ["episodes/b/obs_0000_scene.png"]
    assert move["after_rgb"] == ["episodes/b/obs_0001_wrist.png"]
    assert missing["before_rgb"] == []


def test_rejected_call_cannot_own_execution_when_a_trace_is_incomplete(tmp_path):
    events = [
        {"kind": "decision", "env_id": 0, "payload": {"index": 1, "decision_kind": "move"}},
        {"kind": "decision", "env_id": 1, "payload": {"index": 1, "decision_kind": "move"}},
        {"kind": "decision", "env_id": 0, "payload": {"index": 1, "error": "Invalid arguments"}},
        None,
        {"kind": "execution", "env_id": 0, "payload": {"outcome": "reached"}},
        {"kind": "execution_error", "env_id": 0, "payload": {"error": "Adapter offline"}},
        {"kind": "execution", "env_id": 1, "payload": {"outcome": "blocked"}},
    ]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, events)))
    report = inspect_episode(tmp_path)
    first, other, failed = report["turns"]
    assert first["execution_outcomes"] == failed["execution_outcomes"] == []
    assert other["execution_outcomes"] == ["blocked"]
    assert report["unattached_findings"][0]["trace_line"] == 6
    assert report["incomplete_trace"]
    assert report["decision_count"] == 2


def test_error_classification_does_not_invent_quota_or_root_cause():
    assert error_family("Selected model is at capacity") == "provider_capacity"
    assert error_family("UNAVAILABLE code 503") == "provider_unavailable"
    assert error_family("HTTP429") == "provider_rate_limit_not_proven_quota"
    assert error_family("empty success") == "unclassified"


def test_local_tool_unavailability_is_not_claimed_provider_failure():
    assert error_family("geometry tool unavailable") == "unclassified"


def test_partial_infrastructure_grade_does_not_become_policy_failure(tmp_path):
    (tmp_path / "trace.jsonl").write_text(
        json.dumps({"kind": "decision", "payload": {"index": 1, "decision_kind": "done"}})
    )
    (tmp_path / "result.json").write_text(
        json.dumps(
            {
                "success": False,
                "grade_detail": {"infrastructure_interrupted": True},
                "usage": {"unknown_cost_calls": 1},
            }
        )
    )
    report = inspect_episode(tmp_path)
    assert report["outcome_classification"] == "infrastructure_partial"
    assert not report["turns"][0]["findings"]


def test_failure_before_first_decision_is_inspectable_and_malformed_types_skipped(tmp_path):
    events = [
        {"kind": "execution_error", "payload": {"error": "eligibility UNAVAILABLE 503"}},
        {"kind": {}, "payload": {}},
        {"kind": "decision", "episode": []},
        {"kind": "decision", "env_id": [], "payload": {}},
    ]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, events)))
    report = inspect_episode(tmp_path)
    assert report["decision_count"] == 0
    assert report["unattached_findings"][0]["error_family"] == "provider_unavailable"
    assert report["malformed_trace_lines"] == [2, 3, 4]


def test_coordinates_are_not_mistaken_for_provider_http_status_codes():
    assert error_family("target x0.503 y0.429 outside workspace") == "unclassified"
    assert error_family("angular rate limit") == "unclassified"


def test_unflagged_terminal_error_is_not_declared_a_policy_failure(tmp_path):
    (tmp_path / "trace.jsonl").write_text("")
    (tmp_path / "result.json").write_text(
        json.dumps({"success": False, "error": "BackendError: HTTP503"})
    )
    report = inspect_episode(tmp_path)
    assert report["outcome_classification"] == "unresolved_terminal_error"
    assert report["terminal_error_family"] == "provider_unavailable"
