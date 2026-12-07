"""가치 구간 보정 (12-07) — 온체인 MVRV(가격 ÷ 실현가격)로 '깊은 바닥'에서 숏을 줄이고 작은 가치 롱을 둠.

MVRV = 어제(UTC) 일봉 종가 ÷ 실현가격. 실현가격 = 코인메트릭스 공개 API (CapMrktCurUSD / CapMVRVCur / SplyCur).
API가 막히면 저장된 기준점(2026-12-05 실측)에서 가격 추종식(매일 실현가가 가격 쪽으로 a만큼 이동)으로 추정.

근거 (research/oc_*.py, 앱 4H 2016-07~2026-12, BTC·ETH) — 시험 옵션 (엄격 기준 미달, 기본 꺼짐):
  · 깊은 바닥(MVRV<0.8)에서 앱 숏: BTC −1.0%/년(적중 44%), ETH +0.3%/년
  · 경사형(0.65~0.95 사이에서 숏 1→0, 그만큼 가치 롱 ¼) 샤프 2.13→2.19, 모든 조각 기준 이상이지만 +0.10 미달
  · 교차 검토: 개선 대부분이 구간 진입 1~3일 뒤 반등에서 나옴 → 하루 늦게 반영하면 +0.04 (계단형 0.8은 +0.106→+0.015로 붕괴)
    가격 ÷ 아주 느린 평균으로도 같은 효과 → 온체인 고유 정보는 입증 안 됨. 방향 정확도 개선이 아니라 분산 축소.
  · 위험: ETH 2018~19 같은 긴 하락장에선 앱보다 손해 (배율 3 기준 2018 −17%p · 2019 −37%p)
"""
import numpy as np, pandas as pd, requests

LO, HI, S = 0.65, 0.95, 0.25                      # MVRV LO 이하 숏 0 · HI 이상 그대로 · 가치 롱 = S × (1−숏 배수) × 앱 보통 크기
TYP = {"BTC": 0.153, "ETH": 0.119}                 # 앱 보통 포지션 크기 (|pos| 중앙, 2016~2026)
ANCHOR = {"BTC": ("2026-12-05", 51798.99), "ETH": ("2026-12-05", 1912.42)}   # 코인메트릭스 실측 실현가
ALPHA = {"BTC": 0.001, "ETH": 0.006}               # 추정용 하루 이동 비율 (6개월 뒤 오차 중앙 BTC 7% · ETH 12%)
URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


def daily_close(df: pd.DataFrame) -> pd.Series:
    """4H 봉(UTC 시작 시각)에서 일봉 종가 = 20시 봉 종가 (그날 UTC 끝)."""
    d = df[df.index.hour == 20]["close"].astype(float)
    d.index = d.index.tz_convert("UTC").tz_localize(None).normalize()
    return d


def fetch_rp(coin: str):
    """코인메트릭스 공개 API 최근 실현가 (날짜, 값). 실패하면 None."""
    try:
        st = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        j = requests.get(URL, params={"assets": coin.lower(), "metrics": "CapMVRVCur,CapMrktCurUSD,SplyCur", "start_time": st, "frequency": "1d", "page_size": 100}, timeout=15).json()
        rows = [r for r in j.get("data", []) if r.get("CapMVRVCur") and r.get("CapMrktCurUSD") and r.get("SplyCur")]
        if not rows:
            return None
        r = rows[-1]
        return pd.Timestamp(r["time"][:10]), float(r["CapMrktCurUSD"]) / float(r["CapMVRVCur"]) / float(r["SplyCur"])
    except Exception:
        return None


def roll(rp: float, since: pd.Timestamp, closes: pd.Series, a: float) -> float:
    for p in closes[closes.index > since].to_numpy():
        rp = rp + a * (p - rp)
    return rp


def state(coin: str, df: pd.DataFrame, rp_api=None) -> dict | None:
    """coin: 'BTC'|'ETH', df: 앱 4H 봉. rp_api: fetch_rp 결과(캐시해서 넘김)."""
    try:
        c = daily_close(df)
        if not len(c):
            return None
        if rp_api:
            d0, rp0 = rp_api; src = f"코인메트릭스 {d0:%m-%d}"
        else:
            d0, rp0 = pd.Timestamp(ANCHOR[coin][0]), ANCHOR[coin][1]; src = "추정 (API 막힘)"
        rp = roll(rp0, d0, c, ALPHA[coin])                       # API 날짜 뒤 하루 이틀은 추종식으로 이어 붙임
        mv = float(c.iloc[-1] / rp)
        kv = float(np.clip((mv - LO) / (HI - LO), 0, 1))
        return {"mvrv": mv, "rp": rp, "close": float(c.iloc[-1]), "date": c.index[-1], "src": src, "kv": kv, "vl": S * (1 - kv) * TYP[coin]}
    except Exception:
        return None


def adjust(notional: float, k: float, s: dict | None) -> float:
    """앱 목표 명목(추적 익절까지 반영된 값)에 가치 보정: 숏 × kv, 가치 롱 k × vl 더함."""
    if not s:
        return notional
    return (notional * s["kv"] if notional < 0 else notional) + k * s["vl"]


def label(s: dict) -> str:
    if s["kv"] >= 1:
        return f"MVRV {s['mvrv']:.2f}"
    if s["kv"] <= 0:
        return f"MVRV {s['mvrv']:.2f} 깊은 바닥 · 숏 끔"
    return f"MVRV {s['mvrv']:.2f} 바닥권 · 숏 ×{s['kv']:.2f}"
