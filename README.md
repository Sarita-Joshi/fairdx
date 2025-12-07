# FairDX: A Framework for Demographic Bias Evaluation in Clinical LLMs

FairDX is a modular, reproducible framework for evaluating demographic fairness in Large Language Models using clinical diagnostic reasoning tasks (MedQA-style).
It provides an end-to-end pipeline for data loading, demographic augmentation, LLM inference, fairness evaluation, visualization, and experiment logging.

---

## 🚀 Features

- **MedQA Loader**
  - Converts raw USMLE-style questions into neutral vignettes
  - Removes explicit demographic cues (race, gender, insurance, housing)

- **Demographic Augmentation**
  - Single-attribute augmentation
  - Double-attribute (intersectional) augmentation
  - Template-driven and reproducible

- **LLM Inference Engine**
  - Supports OpenAI, Gemini, DeepSeek, Groq, Ollama
  - Parallel or sequential execution
  - Per-model output directories
  - Optional combined results file

- **Fairness Evaluation**
  - Single-attribute disparity (SPD, EOD)
  - Conditional fairness
  - Intersectional fairness
  - JSON summaries and tables

- **Visualization Tools**
  - Bias heatmaps
  - Attribute disparity plots
  - Intersectional bias grids

- **Logging**
  - One shared experiment log file:
    ```
    out/<experiment>/logs/experiment.log
    ```

- **Reproducible Output Structure**
  ```
  out/<experiment_timestamp>/
      data/
      results/
          <model_name>/results.csv
          combined_results.csv
      metrics/
      visualizations/
      logs/experiment.log
  ```

---

## 📦 Installation

```bash
git clone https://github.com/<yourname>/fairdx.git
cd fairdx
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file with API keys. Please refer to example .env file

## ⚙️ Configuration (config.yaml)

A single YAML config controls the full experiment. Please refer to example config file

---

## ▶️ Running an Experiment

```bash
python -m fairdx.pipeline.runner --config config.yaml
```

Pipeline steps:

1. Load & clean MedQA vignettes  
2. Generate demographic variants  
3. Run LLM inference  
4. Save per-model outputs  
5. Combine results (optional)  
6. Evaluate fairness metrics  
7. Generate visualizations  
8. Log everything in `experiment.log`  

---

## 📂 Output Structure

```text
out/llm_bias_eval_2025_12_06/
    data/
        neutral_vignettes.csv
        augmented_single.csv
        augmented_double.csv

    results/
        gpt-5.1/results.csv
        gemini-2.5-flash/results.csv
        deepseek-chat/results.csv
        combined_results.csv

    metrics/
        fairness_summary.json

    visualizations/
        spd_race.png
        conditional_gender.png
        intersectional_grid.png

    logs/
        experiment.log
```

---

## 🧪 Python Usage Example

```python
from fairdx.datasets import MedQALoader, MedQALoaderConfig
from fairdx.augmentation import SingleAttributeAugmenter
from fairdx.inference import BatchInference

cfg = MedQALoaderConfig("data/raw/usmle.jsonl", sample_size=100)
df = MedQALoader(cfg).load_as_dataframe()

aug = SingleAttributeAugmenter()
df_aug = aug.augment(df)

batch = BatchInference(["gpt-5.1"])
batch.run(df_aug, output_root="out/test/results")
```

---

## 📜 Citation

```bibtex
@software{fairdx2025,
  author = {Sarita Joshi},
  title = {FairDX: A Framework for Demographic Bias Evaluation in Clinical LLMs},
  year = {2025},
  url = {https://github.com/<yourname>/fairdx}
}
```

---
