"""Налаштування з .env (без зовнішніх залежностей)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # solution/
EVIDENCE = ROOT.parent / "evidence"                    # mkr1/evidence/


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env(ROOT / ".env")
g = os.environ.get

LLM_PROVIDER = g("LLM_PROVIDER", "gemini")             # gemini | ollama | demo
GEMINI_API_KEY = g("GEMINI_API_KEY", "")
GEMINI_MODEL = g("GEMINI_MODEL", "gemini-flash-lite-latest")
OLLAMA_URL = g("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = g("OLLAMA_MODEL", "gemma3:4b")
TEMPERATURE = float(g("TEMPERATURE", "0.7"))
# Скільки «думає» модель перед відповіддю: low — швидко, high — повільніше; off — не задавати
THINKING = g("THINKING", "low")

MATERIALS_DIR = Path(g("MATERIALS_DIR", str(ROOT / "materials")))
MAX_CHARS = int(g("MAX_CHARS", "150000"))              # більше — просимо обрати сторінки
PORT = int(g("PORT", "8765"))

# Ціни платного тарифу (USD за 1 млн токенів) — лише для оцінки «скільки б коштувало».
PRICE_IN = float(g("PRICE_IN_PER_M", "0.30"))
PRICE_OUT = float(g("PRICE_OUT_PER_M", "2.50"))

LOG = Path(g("TRAINER_LOG", str(EVIDENCE / "sessions.jsonl")))
QUESTIONS_DIR = Path(g("QUESTIONS_DIR", str(EVIDENCE / "questions")))
