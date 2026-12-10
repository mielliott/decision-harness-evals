from inspect_ai import task, task_with, task_with
from inspect_ai.agent import react
from inspect_ai.model import GenerateConfig
from inspect_ai.tool import bash, python, update_plan
from inspect_harbor import terminal_bench_cpu_only

from agents.passthrough import passthrough
from agents.base_agent import base_agent


@task
def terminalv2():
    return task_with(
        terminal_bench_cpu_only(
            n_tasks=1,
        ),
        solver=react(
            tools=[bash(timeout=300), python(timeout=300), update_plan()],
            model=base_agent(passthrough()),
        ),
        config=GenerateConfig(max_tokens=32000),
    )
