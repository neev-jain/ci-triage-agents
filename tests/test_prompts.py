from ci_triage.agents import single_agent, single_call
from ci_triage.agents.multi_agent import specialist_prompt


def test_every_prompt_explains_hidden_error_counts() -> None:
    prompts = (single_call.SYSTEM_PROMPT, single_agent.SYSTEM_PROMPT, specialist_prompt("test"))
    for prompt in prompts:
        assert "error-looking lines inside" in prompt


def test_only_agents_with_tools_are_told_to_read_omitted_sections() -> None:
    assert "read_lines on that range" in single_agent.SYSTEM_PROMPT
    assert "read_lines on that range" in specialist_prompt("build")
    assert "read_lines" not in single_call.SYSTEM_PROMPT  # it has no tools
