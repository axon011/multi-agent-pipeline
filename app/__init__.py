"""Multi-agent research pipeline.

Load .env before any submodule runs: several modules (guards, usage,
observability) read the environment when they are imported, so loading it
later (it used to happen in app/config.py) silently ignored .env values.
"""
from dotenv import load_dotenv

load_dotenv()
