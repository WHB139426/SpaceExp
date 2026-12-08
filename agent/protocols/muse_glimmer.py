"""Bridge vLLM's structured Muse Glimmer responses to the agent loop."""

from ..types import Message, ModelInput, ModelOutput
from .common import parse_chat_completion, prepare_messages


class MuseGlimmerProtocol:
    def __init__(self, *, reasoning_strength: str = 'high') -> None:
        if reasoning_strength not in {'low', 'medium', 'high', 'xhigh'}:
            raise ValueError("reasoning_strength must be 'low', 'medium', 'high', or 'xhigh'")
        self.reasoning_strength = reasoning_strength

    def render(self, messages: list[Message], tools: list[dict[str, object]]) -> ModelInput:
        return ModelInput(
            messages=prepare_messages(messages),
            tools=tools,
            chat_template_kwargs={'reasoning_strength': self.reasoning_strength},
            tool_choice='auto',
        )

    def parse(self, response: ModelOutput) -> Message:
        return parse_chat_completion(response)
