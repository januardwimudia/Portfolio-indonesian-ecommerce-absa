"""Dashboard health badge contract: exactly one state, inference on/off."""

from src.ui.views import _resolve_health_state

GREEN_LABEL = "Server Connected · Models Ready"
YELLOW_LABEL = "Server Connected · Models not Ready"
RED_LABEL = "Server not Connected"


def test_unreachable_api_is_red_and_disables_inference():
    state = _resolve_health_state(None, "connection refused")

    assert state["label"] == RED_LABEL
    assert state["color"] == "red"
    assert state["inference_enabled"] is False


def test_models_ready_is_green_and_enables_inference():
    state = _resolve_health_state(
        {"status": "healthy", "absa_ready": True},
        None,
    )

    assert state["label"] == GREEN_LABEL
    assert state["color"] == "green"
    assert state["inference_enabled"] is True


def test_models_not_ready_is_yellow_and_disables_inference():
    state = _resolve_health_state(
        {"status": "healthy", "absa_ready": False},
        None,
    )

    assert state["label"] == YELLOW_LABEL
    assert state["color"] == "yellow"
    assert state["inference_enabled"] is False


def test_missing_absa_ready_is_treated_as_yellow_not_green():
    state = _resolve_health_state({"status": "healthy"}, None)

    assert state["label"] == YELLOW_LABEL
    assert state["inference_enabled"] is False


def test_non_dict_payload_without_error_is_yellow():
    state = _resolve_health_state(None, None)

    assert state["label"] == YELLOW_LABEL
    assert state["inference_enabled"] is False


def test_exactly_one_state_per_probe():
    probes = [
        (None, "boom"),
        ({"absa_ready": True}, None),
        ({"absa_ready": False}, None),
    ]
    states = [_resolve_health_state(payload, error) for payload, error in probes]

    assert len({state["label"] for state in states}) == 3
    assert [state["inference_enabled"] for state in states] == [False, True, False]
