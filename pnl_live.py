"""내 실전 손익 (2026-12-29): '내 실전 포지션' 기록(방향·수량·평단)만으로 수수료·펀딩비까지 뺀 손익을 계산.
한 거래 = 포지션을 연 때부터 다 닫거나 반대로 뒤집을 때까지 (추가·줄이기는 같은 거래). 들고 있는 거래는 지금 가격으로 평가.
산 값: 평단 변화로 되짚음 · 판 값: 적은 체결가 → 없으면 저장한 시각의 1분봉 시세 · 펀딩: 비트겟 실제 정산율 × 그때 들고 있던 수량."""
import time
import pandas as pd, requests

B = "https://api.bitget.com/api/v2/mix/market/"; EPS = 1e-9


def _get(path, **p):
    for k in range(3):
        try:
            j = requests.get(B + path, params={"productType": "usdt-futures", **p}, timeout=10).json()
            if j.get("code") == "00000": return j["data"] or []
        except Exception: pass
        time.sleep(0.4 * (k + 1))
    return None


def price_at(sym, t):
    """t(초) 시각의 시세 — 1분봉, 없으면 1시간봉에서 비례."""
    ms = int(t * 1000)
    for g, w in (("1m", 60_000), ("1H", 3_600_000)):
        d = _get("history-candles", symbol=sym, granularity=g, endTime=(ms // w + 1) * w, limit=2) or []
        for x in d:
            if int(x[0]) <= ms < int(x[0]) + w: return float(x[1]) + (float(x[4]) - float(x[1])) * (ms - int(x[0])) / w
    return None


def funding(sym, t0):
    """t0(초) 뒤 정산된 펀딩 [(초, 율)] 오래된 것부터. 실패하면 None."""
    out = []
    for pg in range(1, 40):
        d = _get("history-fund-rate", symbol=sym, pageSize=100, pageNo=pg)
        if d is None: return None
        out += [(int(x["fundingTime"]) / 1000, float(x["fundingRate"])) for x in d]
        if len(d) < 100 or out[-1][0] <= t0: break
    return sorted(x for x in out if x[0] > t0)


def _sq(p):
    q = float((p or {}).get("q", 0) or 0); return {"롱": q, "숏": -q}.get((p or {}).get("dir"), 0.0), float((p or {}).get("e", 0) or 0)


def trades(log, now_pos, now_ts, last, fund, px_at, fee):
    """한 코인의 거래 목록. log: 그 코인 기록(시간순), now_pos: 지금 포지션, last: 지금 가격, fund: [(초, 율)], px_at(초)→시세."""
    ev = []
    if log:
        q, e = _sq(log[0].get("from"))
        if abs(q) > EPS: ev.append((float(log[0]["t"]), q, e, 0.0))                # 기록 전부터 들고 있던 것은 첫 기록 때 평단에 산 것으로
        ev += [(float(x["t"]), *_sq(x.get("to")), float(x.get("px") or 0)) for x in log]
    q, e = _sq(now_pos)
    if not ev and abs(q) > EPS or ev and (abs(ev[-1][1] - q) > EPS or (abs(q) > EPS and abs(ev[-1][2] - e) > 1e-6)): ev.append((float(now_ts), q, e, 0.0))
    T = []; cur = None; pos = avg = 0.0; fi = 0

    def fund_to(t):
        nonlocal fi
        while fi < len(fund) and fund[fi][0] <= t:
            if cur is not None and abs(pos) > EPS: cur["fund"] -= pos * (px_at(fund[fi][0]) or avg) * fund[fi][1]
            fi += 1

    def close(dq, p, t):                                                        # dq만큼 줄임 (부호는 지금 포지션 쪽)
        cur["gross"] += dq * (p - avg); cur["fee"] += abs(dq) * p * fee

    for t, q, e, px in ev:
        fund_to(t)
        if abs(q - pos) < EPS:
            if abs(q) > EPS and e > 0: avg = e                                   # 평단만 고침
            continue
        if abs(pos) > EPS and (q * pos < 0 or abs(q) < EPS):                      # 다 닫기 (뒤집기면 닫고 새로)
            p = px or (e if q * pos < 0 and e > 0 else None) or px_at(t) or last; close(pos, p, t); cur.update(end=t, open=False); T.append(cur); cur = None; pos = avg = 0.0
        if abs(q) < EPS: continue
        if cur is None:
            p = e or px or px_at(t) or last; cur = {"dir": "롱" if q > 0 else "숏", "start": t, "end": None, "open": True, "gross": 0.0, "fee": abs(q) * p * fee, "fund": 0.0}; pos, avg = q, p
        elif abs(q) > abs(pos):                                                  # 추가
            dq = q - pos; p = (q * e - pos * avg) / dq if e > 0 else (px or px_at(t) or last)
            if not 0.7 * avg < p < 1.4 * avg: p = px or px_at(t) or last
            cur["fee"] += abs(dq) * p * fee; avg = e if e > 0 else (pos * avg + dq * p) / q; pos = q
        else:                                                                    # 줄이기 — 평단은 그대로 (고쳐 적었으면 그 값)
            if e > 0: avg = e
            close(pos - q, px or px_at(t) or last, t); pos = q
    fund_to(1e18)
    if cur is not None: cur["gross"] += pos * (last - avg); T.append(cur)
    for x in T: x["net"] = x["gross"] - x["fee"] + x["fund"]
    return T


def summary(T):
    """거래 목록 → 번 돈·잃은 돈 (수수료·펀딩 뺀 뒤)·순손익."""
    n = [x["net"] for x in T]; w = [x for x in n if x > 0]; l = [x for x in n if x <= 0]
    return {"n": len(n), "w": len(w), "gain": sum(w), "loss": sum(l), "net": sum(n), "fee": sum(x["fee"] for x in T), "fund": sum(x["fund"] for x in T)}
