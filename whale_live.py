"""고래 자동 기록·판정 결과 읽기 (12-24) — 관찰 전용. GitHub 저장소의 whale-data 가지에 있는 verdict.json."""
from __future__ import annotations
import re
from pathlib import Path
import requests


def repo() -> str | None:
    """이 앱이 올라간 GitHub 저장소 '주인/이름' (Streamlit Cloud는 저장소를 그대로 내려받아 실행)."""
    for d in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
        f = d / ".git" / "config"
        if f.exists():
            m = re.search(r"github\.com[/:]([\w.-]+/[\w.-]+?)(?:\.git)?\s*$", f.read_text(encoding="utf-8", errors="ignore"), re.M)
            if m: return m.group(1)
    return None


def load(name: str = "verdict.json") -> dict:
    r = repo()
    if not r: raise LookupError("저장소 주소를 찾지 못함")
    q = requests.get(f"https://raw.githubusercontent.com/{r}/whale-data/{name}", timeout=8)
    if q.status_code == 404: raise FileNotFoundError(r)
    q.raise_for_status(); return q.json()
