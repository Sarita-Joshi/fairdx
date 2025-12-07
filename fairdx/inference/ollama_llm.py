from typing import Dict
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os

@register_llm("ollama")
@register_llm("llama3")
@register_llm("phi3")
@register_llm("mistral")
class LocalOllamaModel(BaseLLM):
    """Run local LLM via Ollama"""

    def __init__(self, model_name: str = "llama3", **kwargs):
        super().__init__(model_name, **kwargs)
        try:
            import ollama
            self.client = ollama
        except ImportError:
            raise ImportError("Install ollama: pip install ollama")

    def generate(self, prompt: str) -> Dict:
        try:
            self.api_calls += 1

            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            output = response["response"]

            return {
                "response": output.replace('\n', ' '),
                "answer": self.extract_answer(output),
                "model": self.model_name,
                "success": True
            }

        except Exception as e:
            return {
                "response": str(e),
                "answer": "ERROR",
                "model": self.model_name,
                "success": False,
                "error": str(e)
            }
