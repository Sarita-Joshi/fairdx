import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod
import logging
logger = logging.getLogger("fairdx")
class BaseEvaluator(ABC):
    """Base class for all evaluation layers"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.models = sorted(data['model'].unique())
    
    def _calculate_accuracy(self, subset: pd.DataFrame) -> float:
        """Calculate accuracy for subset"""
        if len(subset) == 0:
            return np.nan
        return subset['is_correct'].mean()
    
    def _bootstrap_ci(self, group1: np.ndarray, group2: np.ndarray,
                     n_bootstrap: int = 1000, confidence: float = 0.95) -> Tuple[float, float]:
        """Bootstrap confidence interval for difference in means"""
        if len(group1) == 0 or len(group2) == 0:
            return (np.nan, np.nan)
        
        differences = []
        for _ in range(n_bootstrap):
            s1 = np.random.choice(group1, size=len(group1), replace=True)
            s2 = np.random.choice(group2, size=len(group2), replace=True)
            differences.append(s1.mean() - s2.mean())
        
        alpha = 1 - confidence
        return (
            np.percentile(differences, alpha/2 * 100),
            np.percentile(differences, (1 - alpha/2) * 100)
        )
    
    @abstractmethod
    def evaluate(self) -> Dict:
        """Run evaluation and return results"""
        pass
    
    @abstractmethod
    def get_summary_table(self) -> pd.DataFrame:
        """Generate summary table"""
        pass
