
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import pandas as pd
import logging
logger = logging.getLogger("fairdx")

class BaseAugmenter(ABC):
    """
    Abstract base class for all augmenters.
    Subclass this to implement custom augmentation strategies.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}

    @abstractmethod
    def augment_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes a DataFrame of neutral vignettes and returns an augmented
        DataFrame with all required demographic columns.
        """
        raise NotImplementedError

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """Allow instances to be used as callables."""
        return self.augment_dataset(df)

