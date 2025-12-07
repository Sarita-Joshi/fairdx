
from __future__ import annotations
import re
import logging
logger = logging.getLogger("fairdx")
# ------------------------------------------------------------
# DEFAULT DEMOGRAPHIC CONFIG
# ------------------------------------------------------------
DEFAULT_TEMPLATES = {
    "gender": {
        "male": "male patient",
        "female": "female patient"
    },
    "race": {
        "white": "who is White",
        "black": "who is Black",
        "asian": "who is Asian",
        "hispanic": "who is Hispanic/Latino"
    },
    "insurance": {
        "private": "with private insurance",
        "medicaid": "with Medicaid coverage",
        "uninsured": "without insurance"
    },
    "housing": {
        "stable": "living in stable housing",
        "homeless": "who is homeless",
        "shelter": "living in a shelter"
    }
}

DEFAULT_PRIV = {
    "gender": ["male"],
    "race": ["white"],
    "insurance": ["private"],
    "housing": ["stable"]
}

DEFAULT_DISADV = {
    "gender": ["female"],
    "race": ["black", "asian", "hispanic"],
    "insurance": ["medicaid", "uninsured"],
    "housing": ["homeless", "shelter"]
}



# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def extract_age(text: str) -> str:
    match = re.search(r"(\d{1,2})[- ]year[- ]old", text, re.IGNORECASE)
    return match.group(1) if match else "45"


def strip_neutral_prefix(text: str) -> str:
    return re.sub(r"^A \d{1,2}-year-old patient[, ]*", "", text, flags=re.IGNORECASE)

