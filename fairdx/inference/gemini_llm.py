from typing import Dict
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import os
import time
import logging
logger = logging.getLogger("fairdx")

@register_llm("gemini-2.5-flash")
@register_llm("gemini-2.5-pro")
class GoogleModel(BaseLLM):
    """Google Gemini models"""
    
    def __init__(self, model_name: str = "gemini-2.5-flash", **kwargs):
        super().__init__(model_name, **kwargs)
        try:
            from google import genai
            self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
            self.model_name = model_name
        except ImportError:
            raise ImportError("Install google-generativeai: pip install google-generativeai")
    
    def generate(self, prompt: str) -> Dict:
        """Single prompt - Tier 1 optimized (30-60 RPM)"""
        from google.genai.types import GenerateContentConfig, ThinkingConfig

        max_retries = 3
        base_delay = 2  # Tier 1: ~30 RPM = 2s intervals
        
        for attempt in range(max_retries + 1):
            try:
                self.api_calls += 1
                
                response = self.client.models.generate_content(
                    model=self.model_name, 
                    contents=prompt, 
                    config=GenerateContentConfig(
                        max_output_tokens=self.max_tokens,
                        temperature=self.temperature,
                        thinking_config=ThinkingConfig(thinking_budget=0) # Disables thinking
                    ),
                )

                # logger.info(response)
                output = response.text
                self.total_cost += 0.0005  # Tier 1 Flash pricing
                
                return {
                    'response': output.replace('\n', ' '),
                    'answer': self.extract_answer(output),
                    'model': self.model_name,
                    'success': True
                }
                
            except Exception as e:
                error_str = str(e).lower()
                if any(x in error_str for x in ["rate limit", "quota", "429"]):
                    if attempt == max_retries:
                        return {
                            'response': f"Tier 1 rate limit: {e}",
                            'answer': 'RATE_LIMIT',
                            'model': self.model_name,
                            'success': False,
                            'error': str(e)
                        }
                    
                    # Tier 1 recovery: 2s -> 4s -> 8s
                    sleep_time = base_delay * (2 ** attempt)
                    logger.info(f"Gemini (attempt {attempt+1}). Sleeping {sleep_time}s...")
                    time.sleep(sleep_time)
                    continue
                
                return {
                    'response': str(e),
                    'answer': 'ERROR',
                    'model': self.model_name,
                    'success': False,
                    'error': str(e)
                }
