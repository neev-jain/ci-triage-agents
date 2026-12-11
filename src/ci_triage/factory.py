"""Build any pipeline by name, the same way everywhere (evaluation, CLI, demo)."""

from __future__ import annotations

from ci_triage.agents.base import CaseInput, Pipeline
from ci_triage.agents.heuristic import heuristic_pipeline
from ci_triage.agents.multi_agent import make_multi_agent_pipeline
from ci_triage.agents.single_agent import make_single_agent_pipeline
from ci_triage.agents.single_call import make_single_call_pipeline
from ci_triage.config import AgentModel, ModelRouting, Settings, load_model_routing
from ci_triage.llm import LLMClient
from ci_triage.reducer import reduce_log, select_relevant

# multi_agent_noverify is an ablation: the same system with the verifier switched off, to
# measure what verification itself contributes.
PIPELINES = ("heuristic", "single_call", "single_agent", "multi_agent", "multi_agent_noverify")
MULTI_AGENT_ROLES = ("supervisor", "test_analyst", "build_analyst", "infra_analyst", "verifier")


def make_pipeline(
    name: str,
    *,
    settings: Settings | None = None,
    routing: ModelRouting | None = None,
    model_override: str | None = None,
    use_cache: bool = True,
    allow_fallback: bool = False,
    tool_rounds: int = 2,
) -> Pipeline:
    """`model_override` replaces every CLOUD model (local ones stay) so that all pipelines in
    a comparison use the same model."""
    if name == "heuristic":
        return heuristic_pipeline
    settings = settings or Settings.from_env()
    routing = routing or load_model_routing()
    client = LLMClient.from_settings(settings, use_cache=use_cache)

    def agent(role: str) -> AgentModel:
        config = routing.for_agent(role)
        if model_override and not config.is_local:
            config = config.model_copy(update={"model": model_override, "extra": {}})
        return config

    if name == "single_call":
        return make_single_call_pipeline(
            client, agent("baseline_single_call"), use_fallback=allow_fallback
        )
    if name == "single_agent":
        return make_single_agent_pipeline(
            client,
            agent("baseline_single_agent"),
            max_tool_rounds=tool_rounds,
            use_fallback=allow_fallback,
        )
    if name in ("multi_agent", "multi_agent_noverify"):
        return make_multi_agent_pipeline(
            client,
            {role: agent(role) for role in MULTI_AGENT_ROLES},
            verify=name == "multi_agent",
            max_attempts=1 + settings.max_verifier_retries,
            max_tool_rounds=tool_rounds,
            use_fallback=allow_fallback,
        )
    raise ValueError(f"unknown pipeline {name!r}; choose from {', '.join(PIPELINES)}")


def prepare_case(
    raw_log: str, *, language: str = "unknown", case_id: str = "log", max_lines: int = 200
) -> CaseInput:
    """Reduce a raw log into what pipelines are shown."""
    return CaseInput(
        case_id, language, raw_log, select_relevant(reduce_log(raw_log), max_lines=max_lines)
    )
