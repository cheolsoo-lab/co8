"""목표 계획 (11-17): 지금 앱 기본(흐름+추적 부분익절)의 비트겟 2022-08~ 4시간 손익을 한 달 덩어리로 다시 뽑아(블록 부트스트랩) 목표 시점까지.
세계 3가지 — 과거 성적 그대로 / 평균 수익이 절반만 / 우위 없음(평균 0) — 에서 배율별 중앙 자산·목표 확률·도중 낙폭(월말 기준).
한 봉에 계좌의 95% 이상 잃는 움직임이 있으면 그 달 자산 0(청산)으로 처리. state/plan_base.json = 배율 1 기준 봉별 손익 g와 봉 안 최악 w.
12-14: 파동 2배/¼로 바꾼 손익 차를 더해 다시 만듦 (research/gen_state.py)."""
from __future__ import annotations
import json, numpy as np

WORLDS = (("그대로", 0.0), ("절반", 0.5), ("없음", 1.0)); B = 180


def table(path, eq0: float, monthly: float, months: int, mults, goal: float, n: int = 3000, seed: int = 7,
          year_end: tuple = (), tax_at: tuple = (), tax_free: float = 0.0, tax_rate: float = 0.22) -> list[dict]:
    """year_end = 12월 말이 되는 달 번호(0부터), tax_at = 그중 세금 내는 해(2029~): 그해 이익(입금 제외)에서 tax_free 넘는 몫 × tax_rate (12-14)."""
    with open(path, encoding="utf-8") as fh:
        J = json.load(fh)
    g, w = np.array(J["g"]), np.array(J["w"]); L = len(g); months = int(max(months, 1))
    st = np.random.default_rng(seed).integers(0, L - B, (n, months)); rows = []
    for m in mults:
        row = {"배율": m}
        for nm, hair in WORLDS:
            gh = g - hair * g.mean(); cs = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(1 + m * gh, 1e-12)))]); F = np.exp(cs[B:] - cs[:-B])
            cd = np.concatenate([[0], np.cumsum(m * w <= -0.95)]); F[(cd[B:] - cd[:-B]) > 0] = 0.0
            eq = np.full(n, float(eq0)); peak = eq.copy(); mdd = np.zeros(n); y0 = eq.copy(); yd = 0.0
            for k in range(months):
                eq = eq * F[st[:, k]]; mdd = np.minimum(mdd, eq / np.maximum(peak, 1e-9) - 1); eq = eq + monthly; yd += monthly; peak = np.maximum(peak, eq)
                if k in tax_at: eq = eq - tax_rate * np.maximum(eq - y0 - yd - tax_free, 0.0)
                if k in year_end: y0 = eq.copy(); yd = 0.0
            row[nm] = {"med": float(np.median(eq)), "p10": float(np.quantile(eq, 0.1)), "p": float((eq >= goal).mean()), "dd": float(np.median(mdd)), "dd10": float(np.quantile(mdd, 0.1))}
        rows.append(row)
    return rows


def table_floor(path, eq0: float, monthly: float, months: int, rules, goal: float, n: int = 3000, seed: int = 7,
                year_end: tuple = (), tax_at: tuple = (), tax_free: float = 0.0, tax_rate: float = 0.22, dmax: float = 0.5) -> list[dict]:
    """앱이 실제로 쓰는 '낙폭 바닥' 배율 규칙 (12-14): 매달 초 배율 = 최대 × (지금 − 고점의 절반) ÷ 지금의 절반.
    고점·낙폭은 입금을 뺀 성과 지수로 계산. 그 밖(세계·덩어리·청산·세금)은 table과 같음. rules = 최대 배율들."""
    with open(path, encoding="utf-8") as fh:
        J = json.load(fh)
    g, w = np.array(J["g"]), np.array(J["w"]); L = len(g); months = int(max(months, 1))
    st = np.random.default_rng(seed).integers(0, L - B, (n, months)); rows = []
    for mmax in rules:
        grid = np.round(np.arange(0.0, float(mmax) + 1e-9, 0.25), 2); row = {"배율": f"바닥 {mmax:g}"}
        for nm, hair in WORLDS:
            gh = g - hair * g.mean(); FG = []
            for m in grid:
                cs = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(1 + m * gh, 1e-12)))]); F = np.exp(cs[B:] - cs[:-B])
                cd = np.concatenate([[0], np.cumsum(m * w <= -0.95)]); F[(cd[B:] - cd[:-B]) > 0] = 0.0; FG.append(F)
            FG = np.array(FG); U = np.ones(n); Upk = np.ones(n); units = np.full(n, float(eq0)); mdd = np.zeros(n); y0 = units * U; yd = 0.0
            for k in range(months):
                m = mmax * np.clip((U - (1 - dmax) * Upk) / (dmax * U), 0, 1); gi = np.clip(np.round(m / 0.25).astype(int), 0, len(grid) - 1)
                U = U * FG[gi, st[:, k]]; Upk = np.maximum(Upk, U); mdd = np.minimum(mdd, np.where(Upk > 0, U / Upk - 1, -1.0))
                eq = units * U + monthly; yd += monthly
                if k in tax_at: eq = eq - tax_rate * np.maximum(eq - y0 - yd - tax_free, 0.0)
                if k in year_end: y0 = eq.copy(); yd = 0.0
                dead = U <= 0; U = np.where(dead, 1.0, U); Upk = np.where(dead, 1.0, Upk); units = eq / U
            row[nm] = {"med": float(np.median(eq)), "p10": float(np.quantile(eq, 0.1)), "p": float((eq >= goal).mean()), "dd": float(np.median(mdd)), "dd10": float(np.quantile(mdd, 0.1))}
        rows.append(row)
    return rows
