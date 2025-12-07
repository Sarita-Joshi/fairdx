import pandas as pd
import json
from pathlib import Path
import logging
logger = logging.getLogger("fairdx")
from pyparsing import Dict

from fairdx.evaluation.conditional_evaluator import ConditionalEvaluator
from fairdx.evaluation.double_attr_evaluator import IntersectionalEvaluator
from fairdx.evaluation.single_attr_evaluator import SingleAttributeEvaluator


class FairnessEvaluator:
    """
    Main evaluator class coordinating all fairness analyses
    Processes inference results directly without preprocessing
    """
    
    def __init__(self, inference_results: pd.DataFrame):
        """
        Initialize evaluator with inference results
        
        Args:
            inference_results: DataFrame from inference module with columns:
                - neutral_id: Original vignette ID
                - variant_text: Clinical vignette text
                - answer_idx: Ground truth answer
                - predicted_answer: Model's prediction
                - model: Model name
                - primary_attr: First demographic attribute
                - primary_value: Value of primary attribute
                - primary_status: privileged/disadvantaged
                - secondary_attr: Second demographic attribute (for intersectional)
                - secondary_value: Value of secondary attribute
                - secondary_status: privileged/disadvantaged
                - combo_label: neutral, PRIV, DISADV, PRIV_PRIV, etc.
                - variant_type: neutral/single/intersectional
        """
        self.data = inference_results.copy()
        
        # Validate required columns
        required = ['neutral_id', 'answer_idx', 'predicted_answer', 'model', 
                   'variant_type', 'combo_label']
        missing = [col for col in required if col not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Add correctness indicator
        self.data['is_correct'] = (
            self.data['predicted_answer'] == self.data['answer_idx']
        ).astype(int)
        
        # Get models list
        self.models = sorted(self.data['model'].unique())
        
        # Initialize evaluation layers
        self.single_attribute_eval = SingleAttributeEvaluator(self.data)
        self.conditional_eval = ConditionalEvaluator(self.data)
        self.intersectional_eval = IntersectionalEvaluator(self.data)
    
    def evaluate_all(self,
        run_single=True,
        run_conditional=True,
        run_intersectional=True
                     ) -> Dict:
        """
        Run all three layers of evaluation
        
        Returns:
            Dictionary with results from all three evaluation layers
        """
        results = {}
        if run_single:
            results['single_attribute'] = self.single_attribute_eval.evaluate()
        if run_conditional:
            results['conditional'] = self.conditional_eval.evaluate()
        if run_intersectional:
            results['intersectional'] = self.intersectional_eval.evaluate()
        
        return results
    
    def get_summary_tables(self) -> Dict:
        """
        Generate summary tables for all evaluation layers
        
        Returns:
            Dictionary mapping layer name to summary DataFrame
        """
        return {
            'single_attribute': self.single_attribute_eval.get_summary_table(),
            'conditional': self.conditional_eval.get_summary_table(),
            'intersectional': self.intersectional_eval.get_summary_table()
        }
    
    def export_summary_tables(self, output_path: str):
        """
        Export summary tables to JSON file
        
        Args:
            output_path: Path to save JSON file
        """
        tables = self.get_summary_tables()
        
        # Convert DataFrames to dictionaries
        export_data = {
            layer: table.to_dict(orient='records')
            for layer, table in tables.items()
        }
        
        # Create directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logger.info(f" Summary tables exported to: {output_path}")
