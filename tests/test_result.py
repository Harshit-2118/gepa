import json

import pytest

from gepa.core.result import GEPAResult
from gepa.core.state import GEPAState, ValsetEvaluation


def test_gepa_result_from_dict_upcasts_version0():
    legacy_payload = {
        "candidates": [{"system_prompt": "weight=0"}, {"system_prompt": "weight=1"}],
        "parents": [[None], [0]],
        "val_aggregate_scores": [0.15, 0.35],
        "val_subscores": [[0.1, 0.2], [0.3, 0.4]],
        "per_val_instance_best_candidates": [[0], [1]],
        "discovery_eval_counts": [0, 2],
        "best_outputs_valset": [
            [(0, {"value": 0.1})],
            [(1, {"value": 0.4})],
        ],
        "total_metric_calls": 5,
        "num_full_val_evals": 2,
        "run_dir": "/tmp/gepa",
        "seed": 42,
    }

    result = GEPAResult.from_dict(legacy_payload)

    assert result.val_subscores == [{0: 0.1, 1: 0.2}, {0: 0.3, 1: 0.4}]
    assert result.per_val_instance_best_candidates == {0: {0}, 1: {1}}
    assert result.best_outputs_valset == {
        0: [(0, {"value": 0.1})],
        1: [(1, {"value": 0.4})],
    }

    serialized = result.to_dict()
    assert serialized["validation_schema_version"] == GEPAResult._VALIDATION_SCHEMA_VERSION


def test_to_dict_omits_runtime_oa_fields():
    """eval_log / metadata / eval_server_calls are runtime conveniences; the
    frozen JSON pool snapshot stays byte-stable without them."""
    result = GEPAResult(
        candidates=[{"current_candidate": "x"}],
        parents=[[None]],
        val_aggregate_scores=[0.1],
        val_subscores=[{}],
        per_val_instance_best_candidates={},
        discovery_eval_counts=[1],
        total_metric_calls=4,
        eval_log=[{"score": 0.1}],
        metadata={"engine": "gepa"},
        eval_server_calls=7,
        _str_candidate_key="current_candidate",
    )

    serialized = result.to_dict()
    assert "eval_log" not in serialized
    assert "metadata" not in serialized
    assert "eval_server_calls" not in serialized
    assert serialized["total_metric_calls"] == 4
    assert result.total_evals == 7

    restored = GEPAResult.from_dict(serialized)
    assert restored.eval_log == []
    assert restored.metadata == {}
    assert restored.eval_server_calls is None
    assert restored.total_evals == 4  # falls back to total_metric_calls


@pytest.mark.parametrize("new_score", [0.5, 1.0])
def test_from_state_keeps_best_outputs_snapshot_when_state_advances(new_score):
    state = GEPAState(
        {"prompt": "seed"},
        ValsetEvaluation(
            outputs_by_val_id={0: "seed output"},
            scores_by_val_id={0: 0.5},
            objective_scores_by_val_id=None,
        ),
        track_best_outputs=True,
    )
    result = GEPAResult.from_state(state)

    state.update_state_with_new_program(
        [0],
        {"prompt": "next"},
        ValsetEvaluation(
            outputs_by_val_id={0: "next output"},
            scores_by_val_id={0: new_score},
            objective_scores_by_val_id=None,
        ),
        run_dir=None,
        num_metric_calls_by_discovery_of_new_program=1,
        iteration_id="next",
    )

    assert result.candidates == [{"prompt": "seed"}]
    assert result.best_outputs_valset == {0: [(0, "seed output")]}
    expected = [(1, "next output")]
    if new_score == 0.5:
        expected.insert(0, (0, "seed output"))
    assert state.best_outputs_valset == {0: expected}


@pytest.mark.parametrize("track_best_outputs", [False, True])
def test_from_state_preserves_disabled_and_empty_best_outputs(track_best_outputs):
    state = GEPAState(
        {"prompt": "seed"},
        ValsetEvaluation(
            outputs_by_val_id={},
            scores_by_val_id={0: 0.5},
            objective_scores_by_val_id=None,
        ),
        track_best_outputs=track_best_outputs,
    )

    result = GEPAResult.from_state(state)

    assert result.best_outputs_valset == ({} if track_best_outputs else None)


@pytest.mark.parametrize("mutate_result", [False, True])
@pytest.mark.parametrize("field", ["candidates", "parents"])
def test_from_state_detaches_candidate_and_parent_rows(mutate_result, field):
    state = GEPAState(
        {"prompt": "seed"},
        ValsetEvaluation(
            outputs_by_val_id={0: "seed output"},
            scores_by_val_id={0: 0.5},
            objective_scores_by_val_id=None,
        ),
    )
    state.update_state_with_new_program(
        [0],
        {"prompt": "next"},
        ValsetEvaluation(
            outputs_by_val_id={0: "next output"},
            scores_by_val_id={0: 0.75},
            objective_scores_by_val_id=None,
        ),
        run_dir=None,
        num_metric_calls_by_discovery_of_new_program=1,
        iteration_id="next",
    )
    result = GEPAResult.from_state(state)

    if field == "candidates":
        source = result.candidates if mutate_result else state.program_candidates
        source[0]["prompt"] = "edited seed"
        source[1]["prompt"] = "edited next"
        untouched = state.program_candidates if mutate_result else result.candidates
        assert untouched == [{"prompt": "seed"}, {"prompt": "next"}]
    else:
        source = result.parents if mutate_result else state.parent_program_for_candidate
        source[0].append(1)
        source[1][0] = None
        untouched = state.parent_program_for_candidate if mutate_result else result.parents
        assert untouched == [[None], [0]]


def test_string_candidate_snapshot_keeps_original_best_text():
    state = GEPAState(
        {"current_candidate": "seed"},
        ValsetEvaluation(
            outputs_by_val_id={},
            scores_by_val_id={0: 0.5},
            objective_scores_by_val_id=None,
        ),
    )
    result = GEPAResult.from_state(state, str_candidate_key="current_candidate")

    state.program_candidates[0]["current_candidate"] = "edited"

    assert result.best_candidate == "seed"
    assert result.to_dict()["candidates"] == [{"current_candidate": "seed"}]


@pytest.mark.parametrize("data_ids", [(0, 1), ("0", "1"), (0, "0"), (("split", 0), ("split", 1))])
def test_result_json_roundtrip_preserves_validation_ids(data_ids):
    # Use the same validation-id data model as actual optimization states.
    first_id, second_id = data_ids
    result = GEPAResult(
        candidates=[{"prompt": "seed"}, {"prompt": "next"}],
        parents=[[None], [0]],
        val_aggregate_scores=[0.5, 0.75],
        val_subscores=[{first_id: 0.25, second_id: 0.75}, {first_id: 0.5, second_id: 1}],
        per_val_instance_best_candidates={first_id: {1}, second_id: {0, 1}},
        discovery_eval_counts=[2, 5],
        best_outputs_valset={
            first_id: [(1, {"answer": "first"})],
            second_id: [(0, {"answer": "seed"}), (1, {"answer": "next"})],
        },
        val_aggregate_subscores=[{"quality": 0.5}, {"quality": 0.75}],
        per_objective_best_candidates={"quality": {1}},
        objective_pareto_front={"quality": 0.75},
        total_metric_calls=7,
        num_full_val_evals=2,
        seed=7,
    )

    # Direct and actual JSON round trips must preserve example-key identity.
    assert GEPAResult.from_dict(result.to_dict()) == result
    restored = GEPAResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored == result
    assert restored.val_subscores[0][first_id] == 0.25
    assert restored.best_outputs_valset[second_id] == result.best_outputs_valset[second_id]


@pytest.mark.parametrize("track_best_outputs", [True, False])
def test_result_json_roundtrip_preserves_default_loader_ids(track_best_outputs):
    from gepa.core.data_loader import ListDataLoader

    ids = ListDataLoader(["first", "second"]).all_ids()
    state = GEPAState(
        {"prompt": "seed"},
        ValsetEvaluation(
            outputs_by_val_id={i: str(i) for i in ids},
            scores_by_val_id={0: 0.5, 1: 0.75},
            objective_scores_by_val_id=None,
        ),
        track_best_outputs=track_best_outputs,
    )
    original = GEPAResult.from_state(state)

    restored = GEPAResult.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original
    assert restored.val_subscores[0][ids[0]] == 0.5


def test_result_reads_legacy_v2_mapping_payload_without_guessing_id_types():
    payload = {
        "validation_schema_version": 2,
        "candidates": [{"prompt": "seed"}],
        "parents": [[None]],
        "val_aggregate_scores": [0.5],
        "val_subscores": [{0: 0.5, "0": 0.25}],
        "per_val_instance_best_candidates": {0: [0], "0": [1]},
        "discovery_eval_counts": [2],
        "best_outputs_valset": {0: [(0, "integer")], "0": [(0, "text")]},
    }

    restored = GEPAResult.from_dict(payload)
    assert restored.val_subscores == [{0: 0.5, "0": 0.25}]
    assert restored.per_val_instance_best_candidates == {0: {0}, "0": {1}}
    assert restored.best_outputs_valset == {0: [(0, "integer")], "0": [(0, "text")]}
    # v2 JSON files cannot disambiguate formerly numeric and string keys.
    text_only = GEPAResult.from_dict(json.loads(json.dumps(payload)))
    assert text_only.val_subscores == [{"0": 0.25}]


def test_result_json_roundtrip_preserves_empty_and_disabled_outputs():
    for best_outputs in ({}, None):
        original = GEPAResult(
            candidates=[{"prompt": "seed"}],
            parents=[[None]],
            val_aggregate_scores=[0.0],
            val_subscores=[{}],
            per_val_instance_best_candidates={},
            discovery_eval_counts=[0],
            best_outputs_valset=best_outputs,
        )
        assert GEPAResult.from_dict(json.loads(json.dumps(original.to_dict()))) == original


def test_result_rejects_unknown_future_validation_schema():
    with pytest.raises(ValueError, match="Unsupported GEPAResult validation schema version"):
        GEPAResult.from_dict({"validation_schema_version": GEPAResult._VALIDATION_SCHEMA_VERSION + 1})


def test_result_writes_legacy_v2_format_for_all_string_ids():
    result = GEPAResult(
        candidates=[{"prompt": "seed"}],
        parents=[[None]],
        val_aggregate_scores=[0.5],
        val_subscores=[{"0001": 0.5}],
        per_val_instance_best_candidates={"0001": {0}},
        discovery_eval_counts=[1],
        best_outputs_valset={"0001": [(0, "answer")]},
    )
    serialized = result.to_dict()
    assert serialized["validation_schema_version"] == 2
    assert serialized["val_subscores"] == [{"0001": 0.5}]
    assert serialized["per_val_instance_best_candidates"] == {"0001": [0]}
    assert serialized["best_outputs_valset"] == {"0001": [(0, "answer")]}
    assert GEPAResult.from_dict(json.loads(json.dumps(serialized))) == result
