from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
import webview

from backend.main import app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


class DesktopApi:
    def __init__(self, base_url: str):
        self._base_url = base_url
        self._window = None

    def attach(self, window) -> None:
        self._window = window

    def pick_folder(self) -> str | None:
        if self._window is None:
            return None
        dialog_type = getattr(getattr(webview, "FileDialog", None), "FOLDER", getattr(webview, "FOLDER_DIALOG", 20))
        res = self._window.create_file_dialog(dialog_type)
        if not res:
            return None
        return str(res[0])

    def save_export(self, project_id: str, kind: str) -> dict:
        if self._window is None:
            return {"saved": False, "error": "Окно приложения недоступно"}

        presets = {
            "report.csv": (f"setlens-{project_id[:8]}.csv", ("CSV таблица (*.csv)",)),
            "report.pdf": (f"setlens-{project_id[:8]}.pdf", ("PDF документ (*.pdf)",)),
            "export.zip": (f"setlens-clean-{project_id[:8]}.zip", ("ZIP архив (*.zip)",)),
        }
        default_name, file_types = presets.get(kind, (f"setlens-{kind}", ("Все файлы (*.*)",)))
        dialog_type = getattr(getattr(webview, "FileDialog", None), "SAVE", getattr(webview, "SAVE_DIALOG", 30))
        res = self._window.create_file_dialog(dialog_type, save_filename=default_name, file_types=file_types)
        if not res:
            return {"saved": False}

        target = Path(res[0] if isinstance(res, (list, tuple)) else res)
        try:
            url = f"{self._base_url}/api/projects/{project_id}/{kind}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            target.write_bytes(data)
            return {"saved": True, "path": str(target)}
        except Exception as exc:
            return {"saved": False, "error": f"Ошибка сохранения: {exc}"}


def main() -> None:
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not _wait_ready(f"{base_url}/api/health", timeout=15.0):
        print("Не удалось запустить локальный сервер SetLens.", file=sys.stderr)
        sys.exit(1)

    bridge = DesktopApi(base_url)
    window = webview.create_window(
        title="SetLens — Аудит датасетов компьютерного зрения",
        url=base_url,
        js_api=bridge,
        width=1360,
        height=860,
        min_size=(1024, 680),
        background_color="#F1F2EF",
    )
    bridge.attach(window)
    try:
        webview.start(gui="edgechromium")
    finally:
        server.should_exit = True
        server_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
