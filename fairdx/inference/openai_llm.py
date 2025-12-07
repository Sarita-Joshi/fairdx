from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os
from openai import OpenAI

@register_llm("gpt-5.1")
@register_llm("gpt-5")
@register_llm("gpt-5-mini")
@register_llm("gpt-4o")
@register_llm("gpt-4o-mini")
class OpenAIModel(BaseLLM):

    PRICING = {
        "gpt-5": {"input": 3.75, "output": 15.00},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    }

    def __init__(self, model_name, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, prompt: str):
        self.api_calls += 1

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        text = response.choices[0].message.content
        usage = response.usage

        if usage:
            self.total_cost += self._cost(usage.prompt_tokens, usage.completion_tokens)

        return {
            "response": text.replace("\n", " "),
            "answer": self.extract_answer(text),
            "model": self.model_name,
        }

    def _cost(self, in_tok, out_tok):
        prices = self.PRICING.get(self.model_name, {"input": 0, "output": 0})
        return (in_tok/1e6 * prices["input"]) + (out_tok/1e6 * prices["output"])
