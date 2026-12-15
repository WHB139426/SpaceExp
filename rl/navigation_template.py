"""Qwen chat template for navigation rollouts and GRPO loss encoding."""

from swift.template.templates.qwen import Qwen3_5Template


class NavigationQwenTemplate(Qwen3_5Template):
    """Keep the generated end token when the Qwen tool query adds its separator."""

    def _swift_prepare_inputs(self, inputs):
        super()._swift_prepare_inputs(inputs)
        separator = self.template_meta.chat_sep
        for previous, query in zip(inputs.messages, inputs.messages[1:]):
            if previous['role'] != 'assistant' or query['role'] != 'tool':
                continue
            content = query['content']
            if isinstance(content, list) and content[:len(separator)] == separator:
                remaining = self._remove_response_separator_overlap(previous['content'], separator)
                query['content'] = remaining + content[len(separator):]

    @staticmethod
    def _add_dynamic_eos(input_ids, labels, loss_scale, suffix_tokens_id):
        # Swift normally supervises an implicit separator. GRPO uses only sampled IDs.
        pass
