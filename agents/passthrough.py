from typing import Sequence

from inspect_ai.agent import AgentState
from inspect_ai.model import (
    ChatMessage,
    Compact,
    get_model,
)
from inspect_ai.tool import Tool, ToolDef, ToolSource


from agents.base_agent import InnerLoop


def passthrough() -> InnerLoop:
    async def generator(
        state: AgentState,
        input_messages: list[ChatMessage],
        tools: Sequence[Tool | ToolDef | ToolSource],
        compact: Compact,
    ) -> AgentState:
        output = await get_model().generate(input_messages, tools)
        state.output = output
        state.messages.append(output.message)
        await compact.record_output(input_messages, output)

        return state

    return generator
