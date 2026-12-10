"""Values in .env must be honoured by modules that read the environment at import.

Regression: app/guards.py, app/usage.py and app/observability.py read os.getenv
when imported, but load_dotenv() only ran later (in app/config.py), so the
quickstart's .env was ignored for prices, DEMO_MODE and Langfuse keys.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_with_env_file(tmp_path, env_text: str, code: str) -> str:
    env_file = tmp_path / "test.env"
    env_file.write_text(env_text, encoding="utf-8")
    runner = textwrap.dedent(
        f"""
        import dotenv
        _orig = dotenv.load_dotenv
        # point load_dotenv at the temp file wherever it is called from
        dotenv.load_dotenv = lambda *a, **k: _orig(dotenv_path={str(env_file)!r})
        {code}
        """
    )
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PRICE_", "LANGFUSE_", "DEMO_MODE", "LLM_"))
    }
    out = subprocess.run(
        [sys.executable, "-c", runner], cwd=ROOT, env=clean, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_usage_prices_come_from_dotenv(tmp_path):
    # import the usage module first, the way a script importing it directly would
    got = _run_with_env_file(
        tmp_path,
        "PRICE_INPUT_PER_MTOK=0.25\n",
        "import app.usage as u; print(u.PRICE_INPUT_PER_MTOK)",
    )
    assert got == "0.25"


def test_demo_mode_comes_from_dotenv_even_when_guards_imported_first(tmp_path):
    got = _run_with_env_file(
        tmp_path,
        "DEMO_MODE=true\n",
        "from app.guards import guards; print(guards.enabled)",
    )
    assert got == "True"
