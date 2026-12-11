from pathlib import Path

import pytest

from ci_triage.config import Settings, load_model_routing


def test_defaults_without_env() -> None:
    s = Settings.from_env({})
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.groq_api_key is None
    assert s.max_verifier_retries == 2


def test_reads_and_coerces_env_values() -> None:
    s = Settings.from_env(
        {
            "GROQ_API_KEY": "gsk_test",
            "MAX_VERIFIER_RETRIES": "3",
            "CACHE_DIR": "/tmp/cache",
        }
    )
    assert s.groq_api_key is not None
    assert s.groq_api_key.get_secret_value() == "gsk_test"
    assert s.max_verifier_retries == 3
    assert s.cache_dir == Path("/tmp/cache")


def test_empty_values_fall_back_to_defaults() -> None:
    assert Settings.from_env({"OLLAMA_BASE_URL": ""}).ollama_base_url == "http://localhost:11434"


def test_secrets_are_masked_in_repr() -> None:
    s = Settings.from_env({"GROQ_API_KEY": "gsk_supersecret"})
    assert "gsk_supersecret" not in repr(s)


def test_routing_file_covers_every_agent() -> None:
    routing = load_model_routing()
    expected = {
        "supervisor",
        "test_analyst",
        "build_analyst",
        "infra_analyst",
        "verifier",
        "baseline_single_call",
        "baseline_single_agent",
    }
    assert expected <= routing.agents.keys()


def test_routing_applies_defaults_and_overrides() -> None:
    routing = load_model_routing()
    assert routing.for_agent("supervisor").max_tokens == 256  # overridden
    assert routing.for_agent("test_analyst").max_tokens == 2048  # overridden
    assert routing.for_agent("test_analyst").temperature == 0.0  # from defaults
    assert routing.for_agent("test_analyst").extra == {"reasoning_effort": "low"}
    assert routing.for_agent("supervisor").is_local
    assert not routing.for_agent("test_analyst").is_local


def test_unknown_agent_gives_helpful_error() -> None:
    with pytest.raises(KeyError, match="known:"):
        load_model_routing().for_agent("planner")


def test_local_models_to_pull() -> None:
    assert load_model_routing().local_ollama_models() == {"qwen3:1.7b"}
