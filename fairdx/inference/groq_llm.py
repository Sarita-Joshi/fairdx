from typing import Dict
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os

@register_llm("llama3-70b")
@register_llm("llama3-70b-versatile")
@register_llm("llama-3.3-70b-versatile")
@register_llm("groq-llama3-70b")
class GroqModel(BaseLLM):
    """Groq LLMs such as llama3-70b"""

    def __init__(self, model_name="llama3-70b-8192", **kwargs):
        super().__init__(model_name, **kwargs)
        try:
            from groq import Groq
            self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        except ImportError:
            raise ImportError("pip install groq")

    def generate(self, prompt: str) -> Dict:
        try:
            self.api_calls += 1

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )

            output = response.choices[0].message.content

            # Groq is free right now, so cost = 0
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
