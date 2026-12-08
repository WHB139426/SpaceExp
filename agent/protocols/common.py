"""Shared helpers for vLLM chat protocols."""

import copy
import json

from ..types import Message, ModelOutput


def parse_value(value: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def prepare_messages(messages: list[Message]) -> list[Message]:
    prepared = copy.deepcopy(messages)
    for message in prepared:
        for call in message.get('tool_calls', []):
            function = call['function']
            if not isinstance(function['arguments'], str):
                function['arguments'] = json.dumps(function['arguments'], ensure_ascii=False)
    return prepared


def parse_chat_completion(response: ModelOutput) -> Message:
    if not isinstance(response, dict):
        raise TypeError('Expected a structured Chat Completions response')
    message: Message = {'role': 'assistant', 'content': response.get('content') or ''}
    reasoning = response.get('reasoning') or response.get('reasoning_content')
    if reasoning:
        message['reasoning_content'] = reasoning

    calls = []
    for call in response.get('tool_calls', []):
        function = call['function']
        try:
            arguments = json.loads(function['arguments'])
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Invalid tool arguments for {function['name']}") from exc
        if not isinstance(arguments, dict):
            raise ValueError(f"Tool arguments for {function['name']} must be a JSON object")
        calls.append({'id': call['id'], 'type': 'function',
                      'function': {'name': function['name'], 'arguments': arguments}})
    if calls:
        message['tool_calls'] = calls
    return message
