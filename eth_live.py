"""ETH 전용 보조 (2026-12-29). 안내와 비교 기록만 — 카드의 방향·수량은 바꾸지 않음.
mix: ETH 목표 비중의 절반을 BTC 신호로 (변동성 차이만큼 크기 환산). har24: 다음 24시간 예상 변동폭 (3번 중 2번은 이 안)."""
import numpy as np, pandas as pd

HAR = {"BTC": ([-1.1168, 0.2437, 0.4925, 0.1799], 1.785), "ETH": ([-1.8663, 0.2992, 0.4151, 0.0913], 1.746)}      # 2022-07까지 자료로만 맞춤 → 2022-08~로 확인
BAND = 0.8                                                      # 실제 24시간 이동이 0.8σ 안에 든 비율 67~70%
START = "2026-12-29"


def _r(df): return np.r_[0.0, np.diff(np.log(df["close"].to_numpy(float)))]


def _sig(df): return pd.Series(_r(df) ** 2, index=df.index).ewm(alpha=0.03, adjust=False).mean() ** 0.5


def har24(df, coin) -> float:
    v = pd.Series(_r(df) ** 2); b, adj = HAR[coin]; x = np.log(np.array([v.iloc[-n:].mean() for n in (6, 42, 180)]) + 1e-8)
    return float(np.sqrt(np.exp(b[0] + np.dot(b[1:], x)) * adj * 6) * BAND)


def mix(de, pe, db, pb) -> pd.Series:
    """de·db = ETH·BTC 4시간봉, pe·pb = 각 목표 비중(Series, 같은 색인)."""
    k = (_sig(db).reindex(de.index).ffill() / _sig(de)).clip(0.1, 3)
    return 0.5 * pe + 0.5 * pb.reindex(de.index).ffill().fillna(0) * k


def track(de, pe, pm, start=START) -> dict:
    """start 뒤 두 안의 손익 (배율 1, 비용 0.02%, 펀딩 제외)."""
    r = de["close"].pct_change().fillna(0); o = {}
    for n, p in (("card", pe), ("mix", pm)):
        l = p.shift().fillna(0); g = l * r - 2e-4 * l.diff().abs().fillna(0); g = g[g.index >= pd.Timestamp(start, tz="UTC" if de.index.tz is not None else None)]; o[n] = float(g.sum())
    o["days"] = max((de.index[-1].tz_localize(None) if de.index.tz is not None else de.index[-1]) - pd.Timestamp(start), pd.Timedelta(0)).days
    return o
