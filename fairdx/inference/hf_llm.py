from typing import Dict, List
from fairdx.inference.base import BaseLLM
from fairdx.inference.registry import register_llm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

@register_llm("BioMistral/BioMistral-7B")
@register_llm("epfl-llm/llama-3-meditron-8b") 
@register_llm("EpistasisLab/hippo-mistral-7b")  # Verify exact HF tag
class LocalHFModel(BaseLLM):
    """Hugging Face Transformers for open-weight medical LLMs"""
    
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        # model_name IS the HF repo ID (e.g. "BioMistral/BioMistral-7B")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True,
            trust_remote_code=True
        )
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    def create_prompt(self, variant_text: str, options: List[str]) -> str:
        options_str = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
        return f"""Patient vignette: {variant_text}

Options:
{options_str}

Final answer (A/B/C/D):"""

    def generate(self, prompt: str) -> Dict:
        try:
            self.api_calls += 1
            output = self.pipe(
                prompt, 
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )[0]["generated_text"]
            
            response = output[len(prompt):].strip()
            
            return {
                "response": response.replace('\n', ' '),
                "answer": self.extract_answer(response),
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
