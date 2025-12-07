from typing import Dict
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os
from openai import OpenAI

@register_llm("deepseek-chat")
@register_llm("deepseek-reasoner")
class DeepSeekModel(BaseLLM):
    """DeepSeek LLMs via OpenAI-compatible HTTP API"""

    def __init__(self, model_name: str = "deepseek-chat", **kwargs):
        super().__init__(model_name, **kwargs)
        import os
        import openai  # you already depend on this for OpenAIModel

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("Set DEEPSEEK_API_KEY in your environment")

        # Use OpenAI client with DeepSeek base URL
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

    def generate(self, prompt: str) -> Dict:
        """Generate response from DeepSeek"""
        try:
            self.api_calls += 1

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            output = response.choices[0].message.content

            # Optional: token-based cost if you want
            usage = getattr(response, "usage", None)
            if usage is not None:
                # Fill this with your actual per-1M-token price if desired
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                total_tokens = prompt_tokens + completion_tokens
                # Example placeholder: very cheap
                cost_per_million = 0.20  # adjust to real DeepSeek pricing
                self.total_cost += (total_tokens / 1_000_000) * cost_per_million

            return {
                "response": output.replace('\n', ' '),
                "answer": self.extract_answer(output),
                "model": self.model_name,
                "success": True,
            }

        except Exception as e:
            return {
                "response": str(e),
                "answer": "ERROR",
                "model": self.model_name,
                "success": False,
                "error": str(e),
            }
