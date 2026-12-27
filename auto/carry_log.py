"""코인끼리 펀딩 모의 기록 (2026-12-27 시작, 돈 없이). 사용: python auto/carry_log.py <저장 폴더> <알림 파일>
규칙은 과거 시험(바이낸스 무기한 936개, 폐지 포함, 2020-08~2026-11: 샤프 1.37, 낙폭 -21%) 뒤 고정 — 결과를 보고 바꾸지 말 것.
 매주 첫 기록(월요일 한국 09시 무렵)에 비트겟 USDT 무기한 코인(주식·금속 제외, 상장 60일 이상) 중 30일 거래대금 중앙값 상위 50개를
 3·7·14·30일 펀딩 순위의 평균으로 줄 세움 → 낮은 1/3 롱, 높은 1/3 숏. 각 쪽 자본의 50%, 변동성 반비례, 코인당 최대 10%.
 매일: 비중이 목표의 1.5배를 넘으면 목표로 줄임(폭등한 숏 막기). 비용 편도 0.1%, 실제 펀딩 반영. 시세가 3번 연속 없으면 폐지로 보고 비용 5%로 정리(그 전엔 그대로 들고 있음).
판정: 26·52·78주에서만. 누적 -12% 아래면 탈락 · 52주부터 샤프 0.7 이상 + 앞·뒤 절반 모두 + 이면 합격 · 78주에도 못 넘으면 탈락."""
import sys, json, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, requests

B = "https://api.bitget.com/api/v2/mix/market/"; S = requests.Session(); H = 3600000; DAY = 24 * H
TOP, FR, CAP, TRIM, COST, DEAD, MISS = 50, 1 / 3, 0.10, 1.5, 0.001, 0.05, 3
LOOKS, SHARPE, STOP = (26, 52, 78), 0.7, -0.12
STABLE = {"USDC", "FDUSD", "TUSD", "DAI", "USDE", "USD1", "BUSD", "PYUSD", "USDD", "RLUSD", "XAUT", "PAXG", "BTCDOM"}


def get(path, **q):
    for k in range(5):
        try:
            r = S.get(B + path, params={"productType": "USDT-FUTURES", **q}, timeout=20)
            if r.status_code == 200 and r.json().get("code") == "00000": time.sleep(0.06); return r.json()["data"]
        except Exception as e: print("재시도", type(e).__name__, flush=True)
        time.sleep(1.5 * (k + 1))
    return None


def funding(sym, t0, t1):
    """t0 < 지급 시각 <= t1 인 펀딩 목록 [(시각, 율)]."""
    out = []
    for page in range(1, 9):
        d = get("history-fund-rate", symbol=sym, pageSize=100, pageNo=page)
        if d is None: return None
        out += [(int(x["fundingTime"]), float(x["fundingRate"])) for x in d]
        if len(d) < 100 or out[-1][0] <= t0: break
    return [(t, r) for t, r in out if t0 < t <= t1]


def weights(end):
    """end(UTC 0시, ms)까지의 자료로 이번 주 목표 비중. 반환 (비중, 코인별 7일 펀딩)."""
    con = get("contracts"); tk = get("tickers")
    if not con or not tk: return None
    ok = {c["symbol"] for c in con if c.get("isRwa") != "YES" and c["symbolStatus"] == "normal" and c["symbolType"] == "perpetual" and c["baseCoin"] not in STABLE}
    pre = sorted((t for t in tk if t["symbol"] in ok), key=lambda t: -float(t["usdtVolume"] or 0))[:130]; R = {}
    for t in pre:
        s = t["symbol"]; k = get("candles", symbol=s, granularity="1Dutc", limit=90)
        if k is None: return None
        k = [x for x in k if int(x[0]) < end]
        if len(k) < 60: continue
        c = np.array([float(x[4]) for x in k]); q = np.array([float(x[6]) for x in k]); R[s] = (float(np.median(q[-30:])), float((c[1:] / c[:-1] - 1)[-30:].std(ddof=1)))
    u = sorted(R, key=lambda s: -R[s][0])[:TOP]; F = {}
    for s in u:
        f = funding(s, end - 30 * DAY, end)
        if f is None: return None
        F[s] = {n: sum(r for t, r in f if t > end - n * DAY) / n for n in (3, 7, 14, 30)}
    F = pd.DataFrame(F).T; score = F.rank(pct=True).mean(axis=1).sort_values(kind="stable"); n = int(len(score) * FR); w = {}
    if n < 5: return None
    for side, sg in ((score.index[:n], 1), (score.index[-n:], -1)):
        z = np.array([1 / max(R[s][1], 0.01) for s in side]); z = z / z.sum() * 0.5
        for _ in range(4): z = np.minimum(z, CAP); z = z / z.sum() * 0.5
        for s, v in zip(side, np.minimum(z, CAP)): w[s] = sg * float(v)
    return w, F[7].to_dict()


def step(P, px, fund):
    """보유 비중 P={sym:{w,tgt,px}} 를 새 가격까지 굴림 → (손익률, 비용률). P를 바꿈."""
    y = c = 0.0; new = {}
    for s, p in P.items():
        q = px.get(s); x = q / p["px"] - 1 if q else 0.0; y += p["w"] * x - p["w"] * fund.get(s, 0.0); new[s] = (p["w"] * (1 + x), q)
    for s, (v, q) in new.items():
        if not q:
            P[s]["miss"] = P[s].get("miss", 0) + 1
            if P[s]["miss"] >= MISS: c += DEAD * abs(v); P.pop(s); continue
        P[s]["w"] = v / (1 + y)
        if q: P[s].update(px=q, miss=0)
        if abs(P[s]["w"]) > TRIM * abs(P[s]["tgt"]): c += COST * abs(P[s]["w"] - P[s]["tgt"]); P[s]["w"] = P[s]["tgt"]
    return y, c


def judge(D, old):
    """정해진 주(LOOKS)에서만, 그때까지의 주간 손익으로 판정. 난 결론은 바뀌지 않음."""
    v = dict(old or {"status": "기록 중", "looks": {}}); v["looks"] = dict(v["looks"]); ev = []
    x = D.assign(d=pd.to_datetime(D.day)); g = x.groupby("week", sort=False).ret.sum().to_numpy()
    x = g[(0 if x.d.iloc[0].dayofweek == 0 else 1):-1]                         # 끝난 주만, 월요일이 아닌 날 시작했으면 첫 토막 주는 뺌
    for k in LOOKS:
        if len(x) < k or str(k) in v["looks"] or v["status"] in ("합격", "탈락"): continue
        z = x[:k]; sh = float(z.mean() / z.std(ddof=1) * 52 ** 0.5); a, b = float(z[: k // 2].sum()), float(z[k // 2:].sum()); t = float(z.sum())
        ok = k >= 52 and sh >= SHARPE and a > 0 and b > 0; v["status"] = "탈락" if t < STOP else "합격" if ok else "탈락" if k == LOOKS[-1] else "계속 관찰"
        v["looks"][str(k)] = {"sum": t, "sharpe": sh, "first": a, "second": b}
        ev.append(f"코인끼리 펀딩 — {k}주 판정: **{v['status']}** (누적 {t:+.1%}, 샤프 {sh:.2f}, 앞 {a:+.1%} / 뒤 {b:+.1%})")
    return v, ev, len(x)


def main(root, notice=None):
    root = Path(root); sf = root / "carry_state.json"; df = root / "carry_daily.csv"; now = dt.datetime.now(dt.timezone.utc); day = now.strftime("%Y-%m-%d"); ts = int(now.timestamp() * 1000)
    st = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else {"eq": 1.0, "ts": None, "day": None, "week": None, "pos": {}, "verdict": None}
    if st["day"] == day: print("오늘 펀딩 기록이 이미 있음"); return 0
    tk = get("tickers")
    if not tk: print("시세 받기 실패"); return 1
    px = {t["symbol"]: float(t["lastPr"]) for t in tk if float(t["lastPr"] or 0) > 0}; P = st["pos"]; y = c = 0.0; first = not P
    if P:
        fu = {}
        for s in P:
            f = funding(s, st["ts"], ts) if s in px else []
            if f is None: print("펀딩 받기 실패", s); return 1
            fu[s] = sum(r for _, r in f)
        y, c = step(P, px, fu)
    wk = "%d-W%02d" % now.isocalendar()[:2]; oldwk = st["week"]; reb = wk != oldwk
    if reb:
        w = weights(ts // DAY * DAY)
        if w is None: print("비중 계산 실패"); return 1
        w, f7 = w; w = {s: v for s, v in w.items() if s in px}; c += COST * sum(abs(w.get(s, 0) - P.get(s, {"w": 0})["w"]) for s in {*w, *P})
        P = {s: {"w": v, "tgt": v, "px": px[s], "f7": f7[s]} for s, v in w.items()}
    net = y - c; keep = st["day"]; st.update(eq=st["eq"] * (1 + net), ts=ts, day=day, week=wk, pos=P)
    row = {"day": day, "week": oldwk or wk, "ret": round(net, 6), "cost": round(c, 6), "eq": round(st["eq"], 6), "n": len(P), "rebalanced": int(reb)}      # 손익은 그때까지 들고 있던 주에 붙임
    D = pd.read_csv(df) if df.exists() and keep else pd.DataFrame(); D = D[D.day <= keep] if len(D) else D                     # 상태 저장 전에 멈춘 실행이 남긴 줄은 버림 (이중 기록 막기)
    D = pd.concat([D, pd.DataFrame([row])], ignore_index=True)
    v, ev, weeks = judge(D, st["verdict"]); st["verdict"] = v; D.to_csv(df, index=False, encoding="utf-8")
    tmp = sf.with_suffix(".tmp"); tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(sf)
    if first: ev.insert(0, "코인끼리 펀딩 모의 기록이 시작됐습니다.")
    nxt = next((k for k in LOOKS if k > weeks), None); L = sorted((s for s in P if P[s]["w"] > 0), key=lambda s: -P[s]["w"]); K = sorted((s for s in P if P[s]["w"] < 0), key=lambda s: P[s]["w"])
    J = {"updated": now.isoformat(timespec="seconds"), "status": v["status"], "looks": v["looks"], "weeks": weeks, "next_look": nxt, "start": str(D.day.iloc[0]), "last": day, "n": len(P), "long": [s[:-4] for s in L], "short": [s[:-4] for s in K]}
    (root / "carry_verdict.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    (root / "CARRY.md").write_text(f"# 코인끼리 펀딩 모의 기록\n\n상태 {v['status']} · 끝난 주 {weeks} · 다음 판정 {nxt or '-'}주 · 마지막 기록 {day}\n\n이번 주 롱: {', '.join(J['long'])}\n\n이번 주 숏: {', '.join(J['short'])}\n\n중간 성적은 일부러 보여 주지 않습니다. 실제 매매용이 아닙니다.\n", encoding="utf-8")
    if ev and notice:
        with open(notice, "a", encoding="utf-8") as h: h.write("\n\n" + "\n\n".join(ev) + "\n")
    print(f"펀딩 기록 {day}: 손익 {net:+.3%} · 자산 {st['eq']:.4f} · {len(P)}개 · 새 비중 {reb}"); return 0


if __name__ == "__main__": sys.exit(main(*sys.argv[1:3]))
