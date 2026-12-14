"""바닥 확인 신호 V1 (12-07) — '바닥을 미리 찍기'가 아니라 '바닥이 확인된 첫 자리'.

V1 = 일봉(UTC) 종가가 25일선을 위로 넘음 & 종가 < 200일선 & MVRV < 1 & 높은 저점(최근 20일 최저 종가 > 그 전 80일 최저 종가).
뜨면: 롱 1 × 앱 보통 크기를 덧댐 (앱 숏은 그대로), 손절 = 신호일 직전 20일 최저가 × 0.98 (4H 종가가 아래면 끝),
+15% 가면 손절을 본전으로, 최대 90일.

근거 (research/bot_*.py) — 시험 옵션 (기본 꺼짐):
  · 바닥을 미리 찍는 신호(깊은 바닥 진입·투매일·RSI 과매도)는 큰 롱 적중 약 23% — 폭락장 아무 날(36%)보다 못함 (p≈0.03, 진입 뒤 15~23% 더 빠져 손절)
  · V1 큰 롱(90일 안 −10%보다 +30% 먼저) 적중: 개발 BTC·ETH 57% / 2022~26 BTC 50% · ETH 43% (폭락장 아무 날 29~36%)
  · 교차 검토: 같은 국면(MVRV<1·200일선 아래) 아무 날 대비로는 우연 수준 (2022~26 p≈0.34) → 정보는 타이밍이 아니라 국면
  · 앱에 덧대기: 샤프 2.13→2.20, 배율 3 연 +126→+143% — 엄격 기준(+0.10) 미달
"""
import numpy as np, pandas as pd

TYP = {"BTC": 0.153, "ETH": 0.119}


def daily(df4: pd.DataFrame, d1: pd.DataFrame | None = None) -> pd.DataFrame:
    """4H(UTC) → 다 끝난 UTC 일봉. 앞쪽 부족분은 거래소 일봉으로 이어 붙임 (200일선용)."""
    g = df4.copy(); g.index = g.index.tz_convert("UTC").tz_localize(None)
    cnt = g["close"].resample("1D").count()
    d = g.resample("1D").agg({"low": "min", "close": "last"})[cnt == 6].dropna()
    if d1 is not None and len(d1):
        o = d1[["low", "close"]].astype(float).copy(); o.index = o.index.tz_convert("UTC").tz_localize(None).normalize()
        d = pd.concat([o[o.index < d.index[0]], d])
    return d[~d.index.duplicated(keep="last")]


def _fires(cond: pd.Series, gap=20) -> pd.Series:
    v = cond.fillna(False).to_numpy(); out = np.zeros(len(v), bool); last = -10 ** 9
    for i in np.where(v)[0]:
        if i - last > gap: out[i] = True
        last = i
    return pd.Series(out, index=cond.index)


def state(coin: str, df4: pd.DataFrame, d1: pd.DataFrame | None, rp: float | None) -> dict | None:
    try:
        d = daily(df4, d1); c = d["close"]
        if len(c) < 120 or not rp:
            return None
        e25 = c.ewm(span=25, adjust=False).mean(); e200 = c.ewm(span=200, adjust=False).mean()
        mv = c / rp                                                     # 실현가는 천천히 움직여 최근 값으로 과거 90일도 근사
        hl = c.rolling(20).min() > c.rolling(80).min().shift(20)
        cond = (c > e25) & (c.shift() <= e25.shift()) & (c < e200) & (mv < 1) & hl
        fi = _fires(cond)
        x = {"date": c.index[-1], "close": float(c.iloc[-1]), "e25": float(e25.iloc[-1]), "e200": float(e200.iloc[-1]), "mvrv": float(mv.iloc[-1]),
             "ok_value": bool(mv.iloc[-1] < 1), "ok_below200": bool(c.iloc[-1] < e200.iloc[-1]), "ok_hl": bool(hl.iloc[-1]), "ok_e25": bool(c.iloc[-1] > e25.iloc[-1])}
        lo_day = c.iloc[-20:].idxmin(); x["low_close"] = float(c.iloc[-20:].min()); x["hl_from"] = lo_day + pd.Timedelta(days=20)
        x["prior_low"] = float(c.iloc[-100:-20].min()) if len(c) >= 100 else np.nan
        # 최근 90일 안 신호 → 지금도 롱 몫이 살아 있나 (4H 종가로 손절·본전 확인)
        x["active"] = False; x["fired"] = None
        recent = c.index[fi & (c.index > c.index[-1] - pd.Timedelta(days=90))]
        if len(recent):
            t0 = recent[-1]; j = c.index.get_loc(t0); e = float(c.iloc[j]); stop = float(d["low"].iloc[max(0, j - 19):j + 1].min()) * 0.98
            g = df4.copy(); g.index = g.index.tz_convert("UTC").tz_localize(None); g = g[g.index >= t0 + pd.Timedelta(days=1)]
            alive = True
            for cl, hi in zip(g["close"].astype(float), g["high"].astype(float)):
                if cl <= stop: alive = False; break
                if hi >= e * 1.15: stop = max(stop, e)
            x.update({"fired": t0, "entry": e, "stop": stop, "active": alive})
        x["n_ok"] = int(x["ok_value"]) + int(x["ok_below200"]) + int(x["ok_hl"]) + int(x["ok_e25"])
        x["sleeve"] = TYP[coin] if x["active"] else 0.0
        return x
    except Exception:
        return None


def label(x: dict, pf: int = 0) -> str:
    if x.get("active"):
        return f"바닥 확인 롱 중 ({x['fired']:%m-%d} {x['entry']:,.{pf}f} · 손절 {x['stop']:,.{pf}f})"
    if not (x["ok_value"] and x["ok_below200"]):
        return "바닥 확인 대상 아님 (MVRV≥1 또는 200일선 위)"
    need = []
    if not x["ok_hl"]:
        need.append(f"{x['hl_from']:%m-%d}까지 종가 {x['low_close']:,.{pf}f} 위 유지 → 높은 저점")
    if not x["ok_e25"]:
        need.append(f"일봉 종가 25일선({x['e25']:,.{pf}f}) 위로")
    return "바닥 확인 대기 · " + " + ".join(need) if need else "바닥 확인 조건 충족 (25일선 넘는 날 신호)"
