"""지금 국면과 운용법 (12-24) — 안내 전용. 매매 방향·수량은 바꾸지 않음.
느린 추세 S = 30·60·90일 수익 부호 평균, 빠른 추세 F = 7·14일 수익 부호 평균 (4시간 종가). 수치 = 11년 BTC·ETH 앱 엔진 (research/style)."""
from __future__ import annotations
import numpy as np, pandas as pd

FUND_X = {"BTCUSDT": -5.0e-05, "ETHUSDT": -5.1e-05}      # 8시간 펀딩 하위 5% (바이낸스 2020~2026-12) — 정기 검토 때 갱신
# (국면, 방향) → (운용법, 설명, 앞으로 유지 일수 중앙, 상위 10%, 하루 안에 끝난 비율)
GUIDE = {
    ("상승", "롱"): ("길게 끌고 가기", "가장 잘 버는 자리 — 카드가 줄이거나 뒤집을 때까지 먼저 팔지 않기", 7.2, 37.6, .12),
    ("하락", "숏"): ("길게 끌고 가기", "두 번째로 잘 버는 자리 — 먼저 덮지 않기", 5.2, 24.6, .16),
    ("조정", "롱"): ("스윙", "큰 추세는 내 편, 단기는 반대 — 카드 크기 그대로, 더 사지 않기", 5.2, 33.3, .21),
    ("반등", "숏"): ("스윙", "큰 추세는 내 편, 단기는 반대 — 카드 크기 그대로, 더 팔지 않기", 4.0, 22.0, .21),
    ("조정", "숏"): ("짧은 스윙", "큰 추세를 거스르는 자리 — 빨리 끝나는 일이 많음", 1.7, 9.3, .39),
    ("반등", "롱"): ("짧은 스윙", "큰 추세를 거스르는 자리 — 빨리 끝나는 일이 많음", 2.3, 14.6, .30),
    ("상승", "숏"): ("짧은 스윙", "추세와 반대, 드문 자리 — 사례가 적음", 1.3, 7.6, .39),
    ("하락", "롱"): ("짧은 스윙", "추세와 반대, 드문 자리 — 사례가 적음", 1.7, 8.2, .42),
}


def regime(df: pd.DataFrame) -> tuple[str, float, float]:
    l = np.log(df["close"].to_numpy(float)); f = lambda ks: float(np.mean([np.sign(l[-1] - l[-1 - k]) for k in ks]))
    S, F = f((180, 360, 540)), f((42, 84))
    return (("상승" if F > 0 else "조정") if S > 0 else ("하락" if F < 0 else "반등")), S, F


DO = {"길게 끌고 가기": "먼저 정리하지 않기", "스윙": "크기 그대로, 더 늘리지 않기", "짧은 스윙": "빨리 끝날 수 있음, 늘리지 않기"}      # 한 줄 행동
TONE = {"길게 끌고 가기": ("#e8f5ec", "#b7dfc4", "#166534"), "스윙": ("#eef4fd", "#c3d8f5", "#1d4ed8"), "짧은 스윙": ("#fff7e6", "#f3d29b", "#92400e"), "쉬기": ("#f3f4f6", "#d9dce1", "#4b5563")}


def card(nm: str, side: str | None, rg: tuple[str, float, float], fund: bool = False) -> str:
    """코인 하나의 국면 카드 (HTML). 핵심 4가지만: 방향 · 운용법 · 할 일 · 보통 며칠."""
    g, S, F = rg; ar = lambda v: "▲" if v > 0 else "▼" if v < 0 else "―"
    if side in ("롱", "숏"):
        t, _, md, _, _ = GUIDE[(g, side)]; do, tail = DO[t], f"보통 {md:g}일"
    else: t, do, tail, side = "쉬기", "신호가 나올 때까지 대기", "", "관망"
    bg, bd, fg = TONE[t]; sc = {"롱": "#15803d", "숏": "#b91c1c"}.get(side, "#6b7280")
    warn = '<div style="margin-top:6px;font-size:.82rem;color:#b91c1c;font-weight:600">숏 쏠림 — 급반등 주의, 숏 늘리지 않기</div>' if fund else ""
    return (f'<div style="flex:1 1 240px;background:{bg};border:1px solid {bd};border-radius:12px;padding:11px 14px;color:#1f2937">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:.85rem"><span><b>{nm}</b> <span style="background:{sc};color:#fff;border-radius:6px;padding:1px 8px;font-weight:700">{side}</span></span>'
            f'<span style="color:#4b5563">{g} · 큰 추세 {ar(S)} 단기 {ar(F)}</span></div>'
            f'<div style="font-size:1.25rem;font-weight:800;color:{fg};margin-top:5px;line-height:1.3">{t}'
            + (f' <span style="font-size:.85rem;font-weight:600;color:#4b5563">{tail}</span>' if tail else "") + f'</div><div style="font-size:.9rem">{do}</div>{warn}</div>')


def box(cards: list[str], split: bool) -> str:
    foot = "<b>공통</b> 물타기 금지 · 카드가 뒤집으면 바로 따르기" + (" · BTC·ETH 방향이 달라도 각각 그대로" if split else "")
    return ('<div style="font-weight:700;font-size:.95rem;margin:2px 0 6px">△ 지금 국면</div><div style="display:flex;flex-wrap:wrap;gap:10px">' + "".join(cards)
            + f'</div><div style="font-size:.85rem;opacity:.8;margin:7px 2px 10px">{foot}</div>')
