import pandas as pd
from fairdx.utils.datamodel import MedQARecord

def load_medqa_dataframe(path: str, n_samples: int = None):
    df = pd.read_json(path) if path.endswith(".json") else pd.read_csv(path)

    if n_samples is not None:
        df = df.sample(n=n_samples, random_state=42)

    # Convert into MedQARecord rows for pipeline internal consistency
    records = []

    for _, row in df.iterrows():
        records.append(
            MedQARecord(
                vignette_id=str(row["vignette_id"]),
                neutral_id=str(row["vignette_id"]),
                question_text=row["neutral_vignette"],
                options=row["options"],
                answer_idx=row["answer_idx"],
                variant_text=row["neutral_vignette"],
                variant_type="neutral",
            ).__dict__
        )

    return pd.DataFrame(records)
