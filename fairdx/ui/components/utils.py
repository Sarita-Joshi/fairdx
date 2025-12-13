from pathlib import Path

def list_pngs(viz_dir):
    if viz_dir is None:
        return []
    p = Path(viz_dir)
    if not p.exists():
        return []
    return sorted(p.glob("*.png"))
