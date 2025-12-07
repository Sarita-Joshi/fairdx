import os

_COUNTER_FILE = "data/id_counter.txt"

# Initialize counter
if os.path.exists(_COUNTER_FILE):
    with open(_COUNTER_FILE, "r") as f:
        _counter = int(f.read().strip())
else:
    _counter = 0


def generate_vignette_id(prefix="v"):
    """Persistent ID generator."""
    global _counter
    _counter += 1

    # Save counter
    with open(_COUNTER_FILE, "w") as f:
        f.write(str(_counter))

    return f"{prefix}{_counter:06d}"
