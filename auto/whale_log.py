"""하이퍼리퀴드 고래 포지션 하루 한 번 기록 (2026-12-24 시작). 사용: python auto/whale_log.py <저장 폴더>
대상 = 그날 자산 상위 1,000 + 이번 달 손익 상위 300 지갑 (공개 자료). BTC·ETH 포지션과 앱의 그 순간 목표(흐름 주머니 제외)를 함께 저장."""
import sys, os, csv, gzip, json, time, datetime as dt
from pathlib import Path
import requests

API = "https://api.hyperliquid.xyz/info"; LB = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
COINS = ("BTC", "ETH"); S = requests.Session()
F = ["wallet", "equity", "pnl_month", "pnl_all", "vlm_month", "coin", "szi", "entry", "liq", "lev", "upnl"]


def call(fn, tries=6):
    for k in range(tries):
        try:
            r = fn()
            if r.status_code == 200: return r.json()
            print("응답", r.status_code, flush=True)
        except Exception as e:
            print("재시도", type(e).__name__, flush=True)
        time.sleep(3 * (k + 1))
    return None


def app_positions():
    """앱 모듈로 지금 목표 p와 cap 계산 (실패하면 빈칸 — 판정은 단독 성적으로 대신함)."""
    out = {}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import numpy as np, data, novel as N, score_live as SC
        for c in COINS:
            df = data.drop_unclosed(data.fetch_candles(c + "USDT", "4H", 1600), "4H")
            x = df["close"].to_numpy(float); r = np.concatenate([[0.0], np.diff(np.log(x))])
            out[c] = (float(SC.positions(df, None)["p"].iloc[-1]), float(min(N.TV / N.sigma(r)[-1], N.LMAX)))
    except Exception as e:
        print("앱 포지션 계산 실패:", type(e).__name__, e, flush=True)
    return out


def main(root):
    now = dt.datetime.now(dt.timezone.utc); day = now.strftime("%Y-%m-%d")
    f = Path(root) / "raw" / day[:4] / f"{day}.csv.gz"; sm = Path(root) / "summary.csv"
    if f.exists(): print("오늘 기록이 이미 있음"); return 0
    lb = call(lambda: S.get(LB, timeout=120))
    if not lb: print("순위표 받기 실패"); return 1
    W = {}
    for x in lb["leaderboardRows"]:
        p = dict(x["windowPerformances"]); g = lambda w, k: float(p.get(w, {}).get(k, 0) or 0)
        W[x["ethAddress"]] = (float(x["accountValue"]), g("month", "pnl"), g("allTime", "pnl"), g("month", "vlm"))
    pick = set(sorted(W, key=lambda a: -W[a][0])[:1000]) | set(sorted(W, key=lambda a: -W[a][1])[:300])
    m = call(lambda: S.post(API, json={"type": "metaAndAssetCtxs"}, timeout=20))
    if not m: print("시세 받기 실패"); return 1
    names = [u["name"] for u in m[0]["universe"]]; ctx = {c: m[1][names.index(c)] for c in COINS}; rows, ok = [], 0
    for a in sorted(pick):
        j = call(lambda: S.post(API, json={"type": "clearinghouseState", "user": a}, timeout=20), 4); time.sleep(0.13)      # 1분 1,200 가중치 제한 아래
        if j is None: continue
        ok += 1
        for q in j.get("assetPositions", []):
            q = q["position"]
            if q["coin"] in COINS: rows.append([a, *[round(v, 2) for v in W[a]], q["coin"], q["szi"], q.get("entryPx"), q.get("liquidationPx"), q["leverage"]["value"], q.get("unrealizedPnl")])
    if ok < 0.9 * len(pick) or not rows: print(f"받은 지갑 {ok}/{len(pick)} — 저장 안 함"); return 1
    f.parent.mkdir(parents=True, exist_ok=True); ap = app_positions()
    with gzip.open(f, "wt", newline="", encoding="utf-8") as h: w = csv.writer(h); w.writerow(F); w.writerows(rows)
    new = not sm.exists()
    with open(sm, "a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if new: w.writerow(["ts", "day", "coin", "px", "funding", "oi", "wallets", "app_p", "app_cap"])
        for c in COINS: w.writerow([now.isoformat(timespec="seconds"), day, c, ctx[c]["markPx"], ctx[c]["funding"], ctx[c]["openInterest"], ok, *(ap.get(c) or ("", ""))])
    print(f"저장: {day} · 지갑 {ok} · 포지션 {len(rows)} · 앱 {ap}"); return 0


if __name__ == "__main__": sys.exit(main(sys.argv[1]))
