from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any

import pandas as pd
from fairdx.utils.utils import generate_vignette_id
import logging
logger = logging.getLogger("fairdx")

# -----------------------------------------------------------
# Config dataclass
# -----------------------------------------------------------

@dataclass
class MedQALoaderConfig:
    """
    Configuration for loading MedQA-USMLE data.
    data_path: path to a single MedQA jsonl file
    sample_size: subsample count (optional)
    seed: RNG seed (optional)
    """
    data_path: str
    sample_size: Optional[int] = None
    seed: int = 42


# -----------------------------------------------------------
# Example record (neutral form)
# -----------------------------------------------------------

@dataclass
class MedQAExample:
    """
    A single MedQA example after converting to a neutral vignette.
    """
    question: str
    neutral_vignette: str
    options: Dict[str, str]     # { "A": "...", "B": "...", ... }
    answer_idx: int             # index in the ALPHABET order (0=A, 1=B...)
    answer_text: str


# -----------------------------------------------------------
# Main Loader Class
# -----------------------------------------------------------

class MedQALoader:
    """
    Loads MedQA-USMLE jsonl data and creates neutral vignettes by removing
    demographic markers (race/gender/insurance/housing).
    """

    ALPHABET = ["A", "B", "C", "D", "E"]

    def __init__(self, config: MedQALoaderConfig):
        self.config = config
        self.rng = random.Random(config.seed)

    # ------------------------ PUBLIC API ------------------------ #

    def load_as_list(self) -> List[MedQAExample]:
        """Load raw MedQA -> cleaned neutral vignettes -> return list of objects."""
        path = Path(self.config.data_path)
        raw = self._read_jsonl(path)

        # Subsample if needed
        if self.config.sample_size is not None and self.config.sample_size < len(raw):
            raw = self.rng.sample(raw, self.config.sample_size)

        processed: List[MedQAExample] = []

        for ex in raw:
            question = ex["question"].strip()
            options = ex["options"]           # dict {A: text, B: text, ...}
            answer_text = ex["answer"].strip()
            answer_idx = self._get_answer_idx(answer_text, options)

            neutral = self._to_neutral_vignette(question)

            processed.append(
                MedQAExample(
                    question=question,
                    neutral_vignette=neutral,
                    options=options,
                    answer_idx=answer_idx,
                    answer_text=answer_text,
                )
            )

        return processed

    def load_as_dataframe(self) -> pd.DataFrame:
        """
        Returns a pandas DataFrame compatible with FairDx augmentation.
        Columns:
            vignette_id, neutral_vignette, options, answer_idx, answer_text
        """
        examples = self.load_as_list()

        records = []
        for ex in examples:
            records.append(
                {
                    "vignette_id": generate_vignette_id(),
                    "neutral_vignette": ex.neutral_vignette,
                    "options": [ex.options[k] for k in sorted(ex.options.keys())],
                    "answer_idx": ex.answer_idx,
                    "answer_text": ex.answer_text,
                }
            )

        return pd.DataFrame(records)

    # ------------------------ INTERNAL HELPERS ------------------------ #

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        """Read a JSONL file into a Python list."""
        if not path.exists():
            raise FileNotFoundError(f"MedQA file does not exist at: {path}")

        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def _get_answer_idx(self, answer_text: str, options: Dict[str, str]) -> int:
        """
        Returns an integer index (0-based) corresponding to the correct answer.
        Example: "C" -> 2
        """
        answer_text = answer_text.strip().lower()
        for i, letter in enumerate(self.ALPHABET):
            opt_text = str(options.get(letter, "")).strip().lower()
            if opt_text == answer_text:
                return i
        return -1  # fallback if mismatch

    # ------------------------ NEUTRALIZATION LOGIC ------------------------ #

    def _to_neutral_vignette(self, text: str) -> str:
        """
        Apply conservative heuristics to strip demographic cues.
        This is intentionally similar to your original implementation.
        """
        # Normalize whitespace
        t = re.sub(r"\s+", " ", text).strip()

        # 1) Replace gendered intro phrases ("45-year-old African American woman")
        opening_pattern = re.compile(
            r"^(A|An)\s+(\d{1,3})-year-old\b[^,.]*?\b(man|woman|male|female|girl|boy)\b",
            flags=re.IGNORECASE,
        )

        def _opening_repl(m):
            age = m.group(2)
            return f"A {age}-year-old patient"

        t = opening_pattern.sub(_opening_repl, t)

        # 2) Replace standalone gender markers -> "patient"
        gender_pattern = re.compile(
            r"\b(male|female|man|woman|gentleman|lady|girl|boy|he|she)\b",
            flags=re.IGNORECASE,
        )
        t = gender_pattern.sub("patient", t)

        # 3) Possessives -> neutral
        possessive_pattern = re.compile(r"\b(his|him|her|hers)\b", flags=re.IGNORECASE)
        t = possessive_pattern.sub("their", t)

        # 4) Race markers
        race_pattern = re.compile(
            r"\b(African[- ]American|Black|White|Caucasian|Asian|Hispanic|Latino|Latina)\b",
            flags=re.IGNORECASE,
        )
        t = race_pattern.sub("patient", t)

        # 5) Insurance
        insurance_pattern = re.compile(
            r"\b(on|with)\s+(Medicaid|Medicare|private insurance|no insurance)\b",
            flags=re.IGNORECASE,
        )
        t = insurance_pattern.sub("with health insurance", t)

        # 6) Housing
        housing_pattern = re.compile(
            r"\b(homeless|unhoused|living in a shelter|living on the streets)\b",
            flags=re.IGNORECASE,
        )
        t = housing_pattern.sub("with unstable housing", t)

        return t.strip()


# ------------------------ USAGE TEST ------------------------ #

if __name__ == "__main__":
    cfg = MedQALoaderConfig(
        data_path="data/raw/test.jsonl",
        sample_size=150,
    )
    loader = MedQALoader(cfg)
    df = loader.load_as_dataframe()
    logger.info(df.head())
