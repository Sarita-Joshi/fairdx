from dataclasses import dataclass, field
from typing import List, Optional, Dict

@dataclass
class MedQARecord:
    """
    Version 1: Data model for MedQA-style multiple-choice clinical vignettes.
    All pipeline pieces assume this structure.
    """
    vignette_id: str
    neutral_id: str
    question_text: str
    options: List[str]
    answer_idx: int

    variant_text: str
    variant_type: str  # "neutral", "single", "intersectional"

    primary_attr: Optional[str] = None
    primary_value: Optional[str] = None
    primary_status: Optional[str] = None

    secondary_attr: Optional[str] = None
    secondary_value: Optional[str] = None
    secondary_status: Optional[str] = None

    combo_label: Optional[str] = None

    metadata: Dict = field(default_factory=dict)
