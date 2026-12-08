"""Preserve OpenRouter tool calls and reasoning across navigation turns."""

from ..types import Message, ModelInput, ModelOutput
from .common import parse_chat_completion, prepare_messages


class OpenRouterProtocol:
    def render(self, messages: list[Message], tools: list[dict[str, object]]) -> ModelInput:
        prepared = prepare_messages(messages)
        for message in prepared:
            reasoning = message.pop('reasoning_content', None)
            if reasoning and not message.get('reasoning_details'):
                message['reasoning'] = reasoning
        return ModelInput(messages=prepared, tools=tools, tool_choice='auto')

    def parse(self, response: ModelOutput) -> Message:
        message = parse_chat_completion(response)
        if isinstance(response, dict) and response.get('reasoning_details'):
            message['reasoning_details'] = response['reasoning_details']
        return message
