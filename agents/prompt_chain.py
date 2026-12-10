from typing import Sequence

from inspect_ai.agent import AgentState
from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    Compact,
    get_model,
)
from inspect_ai.tool import Tool, ToolChoice, ToolDef, ToolSource


from agents.base_agent import InnerLoop


def prompt_chain(task: str, reasoning_steps: Sequence[str]) -> InnerLoop:
    async def inner_loop(
        state: AgentState,
        input_messages: list[ChatMessage],
        tools: Sequence[Tool | ToolDef | ToolSource],
        compact: Compact,
    ) -> AgentState:
        
        for prompt in reasoning_steps:
            await generate(
                state,
                input_messages,
                tools,
                "none",
                compact,
                f"Before you do any work, tell me the following: {prompt}\n\n",
            )

        await generate(
            state,
            input_messages,
            tools,
            "auto",
            compact,
            task,
        )

        return state

    return inner_loop


async def generate(
    state, input_messages, tools, tool_choice: ToolChoice, compact, prompt
):
    input_messages.append(ChatMessageUser(content=prompt))
    output = await get_model().generate(
        input_messages,
        tools,
        tool_choice=tool_choice,
    )
    input_messages.append(output.message)
    await compact.record_output(input_messages, output)

    state.messages.append(output.message)
    state.output = output
