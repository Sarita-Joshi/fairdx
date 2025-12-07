from pathlib import Path
from dotenv import load_dotenv

# Load .env automatically when FairDx is imported
env_path = Path(".") / ".env"
if env_path.exists():
    load_dotenv(env_path)

