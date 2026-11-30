"""Запуск тренажера: python app.py  →  відкриється http://localhost:8765"""
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from trainer import config, materials  # noqa: E402
from trainer.server import serve  # noqa: E402


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else config.PORT
    srv = serve(port)
    url = f"http://localhost:{port}"
    mats = materials.list_materials()
    print(f"Тренажер запущено: {url}")
    print(f"Модель: {config.LLM_PROVIDER} ({config.GEMINI_MODEL if config.LLM_PROVIDER == 'gemini' else config.OLLAMA_MODEL})")
    if config.LLM_PROVIDER == "gemini" and not config.GEMINI_API_KEY:
        print("УВАГА: у solution/.env немає GEMINI_API_KEY. Без ключа можна спробувати LLM_PROVIDER=demo.")
    print(f"Матеріалів у {config.MATERIALS_DIR}: {len(mats)}")
    print(f"Журнал: {config.LOG}\nЗупинити: Ctrl+C")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nЗупинено.")


if __name__ == "__main__":
    main()
