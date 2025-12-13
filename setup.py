from setuptools import setup, find_packages
from pathlib import Path


this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")
setup(
    name="fairdx",
    version="1.0.0",
    author="Sarita Joshi",
    description="A framework for demographic bias evaluation in clinical LLMs",
    packages=find_packages(),
    python_requires=">=3.9",

    install_requires=[
        "pandas",
        "numpy",
        "tqdm",
        "matplotlib",
        "seaborn",
        "openai",
        "google-generativeai",
        "anthropic",
        "groq",
        "python-dotenv",
        "gradio",
        "plotly"
    ],

    entry_points={
        "console_scripts": [
            "fairdx=fairdx.cli:main",
        ]
    }
)
