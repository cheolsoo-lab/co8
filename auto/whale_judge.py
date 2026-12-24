"""고래 기록 자동 판정. 규칙은 2026-12-24, 새 기록이 쌓이기 전에 고정 — 결과를 보고 바꾸지 말 것.
과거 체결 복원(지갑 1,000개, 2025-06~2026-12)으로 먼저 판정해 H1·H2·H3은 탈락. 새 기록으로는 H4·H5만 판정.
 H4 가까운 청산 물량(30% 안)이 많은 쪽으로 · H5 고래 전체 쏠림 반대로 (시장조성자로 보이는 지갑은 뺌)
 최근 60번(최소 30번) 기록 기준 z, clip(z/2,-1,1) → 앱 포지션에 0.25*신호*cap을 더해 앱만 했을 때와 비교.
판정 시점 = 신호 기록 120·240·365개, 딱 3번. 합격 = 같은 위험 차 > 0, 앞·뒤 절반 > 0, BTC·ETH 각각 > 0, 20일 블록 재추출 p < 0.10/(2신호*3번).
 차 <= 0 이면 탈락, 365번째에도 불합격이면 탈락. 합격해도 앱 규칙은 자동으로 바꾸지 않음(사람이 확인)."""
import sys, json, gzip, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd

H = {"H4": "가까운 청산 물량 쪽으로", "H5": "고래 전체 쏠림 반대로"}
PAST = {"고래 전체 쏠림 따라가기": "탈락 (연 -2.8%, 536일)", "잘 버는 고래 따라가기": "탈락 (연 -9.4%, 113일)", "잃는 고래 반대로": "탈락 (연 -7.5%, 430일)"}      # 2026-12-24 과거 복원 판정
LOOKS = (120, 240, 365); WIN = 60; WMIN = 30; ALPHA = 0.10 / (len(H) * len(LOOKS)); COST = 0.0002; COINS = ("BTC", "ETH")


def features(root):
    s = pd.read_csv(Path(root) / "summary.csv"); out = []
    for (day, c), g in s.groupby(["day", "coin"]):
        r = g.iloc[-1]; row = {"day": day, "ts": r.ts, "coin": c, "px": float(r.px), "p": r.app_p, "cap": r.app_cap}
        f = Path(root) / "raw" / day[:4] / f"{day}.csv.gz"
        if f.exists():
            d = pd.read_csv(f); d = d[(d.coin == c) & (d.vlm_month <= 100 * d.equity.clip(lower=1))]
            n = d.szi.astype(float) * row["px"]; b = lambda m: float(n[m].sum() / n[m].abs().sum()) if n[m].abs().sum() > 0 else np.nan
            liq = pd.to_numeric(d.liq, errors="coerce") / row["px"] - 1; dn = n[(n > 0) & (liq < 0) & (liq >= -.3)].sum(); up = -n[(n < 0) & (liq > 0) & (liq <= .3)].sum()
            row.update(H5=-b(n == n), H4=float((up - dn) / (up + dn)) if up + dn > 0 else 0.0,
                       wallets=int(d.wallet.nunique()), long=float(n[n > 0].sum()), short=float(-n[n < 0].sum()), liq_dn=float(dn), liq_up=float(up))
        out.append(row)
    return pd.DataFrame(out).sort_values("day")


def evaluate(X):
    """신호별 하루 손익 (앱, 앱+신호). 기록 간격이 3일 넘으면 그 구간은 뺌."""
    P = {}
    for c in COINS:
        x = X[X.coin == c].set_index("day").copy(); t = pd.to_datetime(x.ts, utc=True)
        x["r"] = x.px.shift(-1) / x.px - 1; x.loc[((t.shift(-1) - t).dt.total_seconds() > 3 * 86400).to_numpy(), "r"] = np.nan
        x["p"] = pd.to_numeric(x.p, errors="coerce"); x["cap"] = pd.to_numeric(x.cap, errors="coerce")
        for h in H:
            v = x[h].astype(float); z = (v - v.rolling(WIN, min_periods=WMIN).mean()) / v.rolling(WIN, min_periods=WMIN).std(); x["s" + h] = (z / 2).clip(-1, 1)
        P[c] = x
    R = {}
    for h in H:
        D = {}
        for c in COINS:
            x = P[c]; q = x.p + 0.25 * x["s" + h] * x.cap; f = lambda w: w * x.r - COST * w.diff().abs().fillna(0)
            D[c] = pd.DataFrame({"a": f(x.p), "b": f(q)})
        j = pd.concat(D, axis=1).dropna(); R[h] = j
    return R, P


def stat(j, seed=7, B=4000):
    a = j.xs("a", axis=1, level=1); b = j.xs("b", axis=1, level=1)
    def diff(u, v):
        k = u.std() / v.std() if v.std() > 0 else 1.0; return np.log1p(np.clip(k * v, -.95, None)) - np.log1p(np.clip(u, -.95, None))
    d = diff(a.mean(axis=1), b.mean(axis=1)).to_numpy(); n = len(d); L = min(20, max(n // 5, 1)); rng = np.random.default_rng(seed)
    s = rng.integers(0, n, (B, n // L + 1)); ix = ((s[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]; m = d.mean()
    p = float((np.sum((d - m)[ix].mean(axis=1) >= m) + 1) / (B + 1)); h = n // 2
    return {"n": n, "diff": float(m * 365), "first": float(d[:h].mean() * 365), "second": float(d[h:].mean() * 365), "coins": {c: float(diff(a[c], b[c]).mean() * 365) for c in COINS}, "p": p}


def judge(R, old):
    """정해진 시점(LOOKS)에서만, 그 시점까지의 자료로 판정. 한 번 난 결론은 바뀌지 않음."""
    V, ev = dict(old), []
    for h, j in R.items():
        v = dict(V.get(h) or {"status": "기록 중", "looks": {}}); v["looks"] = dict(v["looks"])
        for k in LOOKS:
            if len(j) < k or str(k) in v["looks"] or v["status"] in ("합격", "탈락"): continue
            t = stat(j.iloc[:k]); v["looks"][str(k)] = t
            ok = t["diff"] > 0 and t["first"] > 0 and t["second"] > 0 and min(t["coins"].values()) > 0 and t["p"] < ALPHA
            v["status"] = "합격" if ok else ("탈락" if t["diff"] <= 0 or k == LOOKS[-1] else "계속 관찰")
            ev.append(f"{h} {H[h]} — {k}개 기록 판정: **{v['status']}** (같은 위험 연 {t['diff']:+.1%}, 앞 {t['first']:+.1%} / 뒤 {t['second']:+.1%}, BTC {t['coins']['BTC']:+.1%} · ETH {t['coins']['ETH']:+.1%}, p {t['p']:.3f} · 합격선 {ALPHA:.4f})")
        V[h] = v
    return V, ev


def main(root):
    root = Path(root); X = features(root); R, P = evaluate(X); vf = root / "verdict.json"; old = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else {}
    V, ev = judge(R, old.get("signals", {})); days = int(X.day.nunique()); last = str(X.day.iloc[-1]); n = max((len(j) for j in R.values()), default=0)
    if days == 1 and not old: ev.insert(0, "첫 기록이 저장됐습니다. 이제 매일 자동으로 쌓입니다.")
    nxt = next((k for k in LOOKS if k > n), None); now = {}
    for c in COINS:
        x = P[c].iloc[-1]; now[c] = {k: (None if pd.isna(x.get(k)) else round(float(x[k]), 4)) for k in ("px", *H, "long", "short", "liq_dn", "liq_up", "wallets", *("s" + h for h in H))}
    left = None if nxt is None else int(nxt - n + (max(WMIN - days, 0) if n == 0 else 0)); J = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "last": last, "days": days, "n": n, "next_look": nxt, "left": left, "names": H, "past": PAST, "signals": V, "now": now, "alpha": ALPHA}
    vf.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# 고래 기록 자동 판정\n\n마지막 기록 {last} · 기록 {days}일 · 판정에 쓸 수 있는 신호 {n}개" + (f" · 다음 판정까지 약 {left}일" if left else ""), "\n| 신호 | 상태 | 판정 기록 |\n|---|---|---|"]
    for k, v in PAST.items(): md.append(f"| {k} | 탈락 | 과거 복원 판정: {v} |")
    for h in H: md.append(f"| {H[h]} | {V[h]['status']} | " + (" · ".join(f"{k}개: {t['diff']:+.1%} (p {t['p']:.3f})" for k, t in V[h]["looks"].items()) or "-") + " |")
    md.append("\n중간 성적은 일부러 보여 주지 않습니다 (중간에 보고 결정하면 우연에 속기 쉬움). 합격해도 앱 규칙은 자동으로 바뀌지 않습니다.")
    (root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    nf = root / "notice.md"; nf.unlink(missing_ok=True)
    if ev: Path(sys.argv[2] if len(sys.argv) > 2 else nf).write_text("\n\n".join(ev) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__": main(sys.argv[1])
