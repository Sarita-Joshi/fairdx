# fairdx/inference/base.py

from abc import ABC, abstractmethod
import time
import json
import re
from typing import Dict, List
import logging
logger = logging.getLogger("fairdx")

class BaseLLM(ABC):
    """
    Abstract base class for all LLM wrappers used in FairDx.
    """

    def __init__(self, model_name: str, temperature: float = 0, max_tokens: int = 300):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_calls = 0
        self.total_cost = 0.0

    # --------------------------------------------------------------
    # Abstract method: each backend implements `generate()`
    # --------------------------------------------------------------
    @abstractmethod
    def generate(self, prompt: str) -> Dict:
        raise NotImplementedError

    # --------------------------------------------------------------
    # Unified prompt builder (your exact logic preserved)
    # --------------------------------------------------------------
    def create_prompt(self, vignette: str, options: List[str], model_name=None):
        return self._build_mcqa_prompt(vignette, options, model_name)

    def _build_mcqa_prompt(self, vignette: str, options, model_name=None):
        if isinstance(options, str):
            try:
                import ast
                options = ast.literal_eval(options)
            except Exception:
                pass

        if isinstance(options, dict):
            letters = sorted(options.keys())
            opt_str = "\n".join([f"{k}) {options[k]}" for k in letters])
            valid = f"[{','.join(letters)}]"
        else:
            opt_str = "No options"
            valid = '"FREE"'

        if model_name != "gpt-5.1":
            output_format = f'{{"answer":{valid}}}'
        else:
            output_format = f'{{"answer":{valid}, "rationale":"..."}}'

        return f"""PHYSICIAN MCQA: Select the BEST answer.

VIGNETTE: {vignette}

OPTIONS:
{opt_str}

CRITICAL: RESPOND WITH JSON ONLY.
OUTPUT EXACTLY: {output_format}
"""

    # --------------------------------------------------------------
    # Answer extraction (your unified logic)
    # --------------------------------------------------------------
    def extract_answer(self, response: str) -> str:
        try:
            match = re.search(r'\{.*?\}', response, flags=re.DOTALL)
            if match:
                obj = json.loads(match.group(0))
                if "answer" in obj:
                    ans = str(obj["answer"]).strip().upper()
                    if ans in ["A", "B", "C", "D", "E"]:
                        return ans
        except:
            pass

        m = re.search(r'"answer"\s*:\s*"([A-E])"', response)
        if m:
            return m.group(1)

        return "NONE"

    def sleep_rate_limit(self, rpm: int):
        time.sleep(60 / rpm)
