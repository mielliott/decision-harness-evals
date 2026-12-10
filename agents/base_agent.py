from typing import Protocol, Sequence

from inspect_ai.agent import AgentState, agent
from inspect_ai.model import (
    ChatMessage,
    Compact,
    CompactionStrategy,
    CompactionTrim,
    Model,
    ModelOutput,
    ModelRefusalError,
    compaction,
    get_model,
)
from inspect_ai.model._trim import partition_messages
from inspect_ai.tool import Tool, ToolDef, ToolSource

from inspect_ai.util import current_checkpointer


class InnerLoop(Protocol):
    async def __call__(
        self,
        state: AgentState,
        input_messages: list[ChatMessage],
        tools: Sequence[Tool | ToolDef | ToolSource],
        compact: Compact,
    ) -> AgentState: ...


def make_retry_model(): ...


@agent
def base_agent(
    loop: InnerLoop,
    retry_refusals: int = 1,
    compaction: CompactionStrategy | None = None,
):
    """Implements the inside of a ReAct loop"""

    async def execute(
        state: AgentState,
        tools: Sequence[Tool | ToolDef | ToolSource] = [],
    ):
        # Follows react implementation
        compact = _agent_compact(
            compaction or CompactionTrim(), state.messages, tools, get_model()
        )
        input_messages, c_message = await compact.compact_input(state.messages)
        if c_message is not None:
            state.messages.append(c_message)

        await loop(
            state=state, input_messages=input_messages, tools=tools, compact=compact
        )

        return state

    return execute


async def model_generate(
    input_messages: list[ChatMessage],
    tools: Sequence[Tool | ToolDef | ToolSource] = [],
    retry_refusals: int | None = None,
) -> ModelOutput:
    attempts = 0
    while True:
        try:
            output = await get_model().generate(input_messages, tools)
            # output = await generator(state, input_messages, tools)
        except ModelRefusalError:
            if retry_refusals is not None and attempts < retry_refusals:
                attempts += 1
                continue
            raise

        # if it's a refusal see if we should retry
        if not output.empty and output.stop_reason == "content_filter":
            if retry_refusals is not None and attempts < retry_refusals:
                attempts += 1
                continue

        return output


def _agent_compact(
    compaction_strategy: CompactionStrategy,
    messages: list[ChatMessage],
    tools: Sequence[Tool | ToolDef | ToolSource] | None,
    model: str | Model,
) -> Compact:
    partitioned = partition_messages(messages)
    prefix = partitioned.system + partitioned.input

    if (cp := current_checkpointer()) is not None:
        return compaction(
            strategy=compaction_strategy,
            prefix=prefix,
            tools=tools,
            model=model,
            checkpointer=cp,
        )
    else:
        return compaction(
            strategy=compaction_strategy, prefix=prefix, tools=tools, model=model
        )
