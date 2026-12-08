"""Nemotron chat-template settings and structured tool calls."""

from ..types import Message, ModelInput, ModelOutput
from .common import parse_chat_completion, prepare_messages


class NemotronProtocol:
    def __init__(self, *, enable_thinking: bool = True, medium_effort: bool = False) -> None:
        self.enable_thinking = enable_thinking
        self.medium_effort = medium_effort

    def render(self, messages: list[Message], tools: list[dict[str, object]]) -> ModelInput:
        return ModelInput(
            messages=prepare_messages(messages),
            tools=tools,
            chat_template_kwargs={
                'enable_thinking': self.enable_thinking,
                'medium_effort': self.medium_effort,
            },
            tool_choice='auto',
        )

    def parse(self, response: ModelOutput) -> Message:
        return parse_chat_completion(response)
