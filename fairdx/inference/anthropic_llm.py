from typing import Dict
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os

@register_llm("claude-3-sonnet")
@register_llm("claude-sonnet-3-5-20241022")
@register_llm("claude-3-opus")
class AnthropicModel(BaseLLM):
    """Anthropic Claude models"""
    
    def __init__(self, model_name: str = "claude-sonnet-3-5-20241022", **kwargs):
        super().__init__(model_name, **kwargs)
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")
    
    def generate(self, prompt: str) -> Dict:
        """Generate response from Claude"""
        try:
            self.api_calls += 1
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            
            output = response.content[0].text
            self.total_cost += 0.015  # Approximate cost
            
            return {
                'response': output.replace('\n', ' '),
                'answer': self.extract_answer(output),
                'model': self.model_name,
                'success': True
            }
        except Exception as e:
            return {
                'response': str(e),
                'answer': 'ERROR',
                'model': self.model_name,
                'success': False,
                'error': str(e)
            }
