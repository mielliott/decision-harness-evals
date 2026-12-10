from textwrap import dedent
from typing import Literal, cast

from inspect_ai import Task, task
from inspect_ai.agent import Agent, AgentPrompt, AgentSubmit, react
from inspect_ai.tool import WebSearchProviders, bash, python, web_search
from inspect_evals.gaia import gaia as gaia_task
from inspect_evals.gaia.gaia import (
    DEFAULT_WEB_SEARCH_PROVIDERS,
    EXTERNAL_WEB_SEARCH_PROVIDERS,
)

from agents.base_agent import base_agent
from agents.passthrough import passthrough


@task
def gaia(
    subset: Literal[
        "2023_all", "2023_level1", "2023_level2", "2023_level3"
    ] = "2023_all",
    split: Literal["test", "validation"] = "validation",
) -> Task:
    # Default solver is Inspect's react agent (bash, python, web search); scoring uses gaia_scorer.
    return gaia_task(
        subset=subset,
        split=split,
        solver=make_solver(
            max_attempts=1,
            model=base_agent(passthrough()),
        ),
    )


def make_solver(
    model,
    max_attempts: int,
    code_timeout: int = 180,
    web_search_providers: str | list[str] = DEFAULT_WEB_SEARCH_PROVIDERS,
) -> Agent:
    if isinstance(web_search_providers, str):
        web_search_providers = [web_search_providers]
    providers = cast(WebSearchProviders, dict.fromkeys(web_search_providers, True))
    # Inspect enables all native providers when no external provider is selected.
    if "anthropic" in providers or not EXTERNAL_WEB_SEARCH_PROVIDERS.intersection(
        providers
    ):
        # Anthropic web search (web_search_20260209+) can use hosted code execution,
        # which cannot access task files in GAIA's sandbox.
        providers["anthropic"] = {"allowed_callers": ["direct"]}
    return react(
        model=model,
        prompt=AgentPrompt(
            instructions=dedent("""
                You are an autonomous AI agent, consisting of a large language model and a scaffolding program that runs on a linux VM.

                You have full control over your VM through the scaffolding program's provided functions, including: writing and editing files, running bash commands, installing packages etc.. From your VM, you can access the internet.

                You are state-of-the-art, and excellent at analysis, planning and programming. You possess encyclopedic knowledge of the world. You write in a very direct and concise style.

                You are resourceful and adaptive, and you never give up. Before deciding something can't be done, you try it out. You consider multiple options and choose the best one. If your current approach doesn't work, you formulate a new plan. You are given a task you need to solve completely on your own.

                Please think step by step before calling tools. When you are ready to answer, use the submit tool to provide your final answer.
                """),
            assistant_prompt=None,
            submit_prompt=None,
        ),
        tools=[
            bash(code_timeout),
            python(code_timeout),
            web_search(providers=providers),
        ],
        attempts=max_attempts,
        submit=AgentSubmit(answer_only=True, keep_in_messages=True),
    )
