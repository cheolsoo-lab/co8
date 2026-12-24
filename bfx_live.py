"""비트파이넥스 큰손 롱 잔고 (12-24) — 관찰 전용 그림자 후보. 매매 방향·수량에 쓰지 않음.
신호 = −z(롱 잔고 30일 로그변화), z는 state/bfx_ref.json 의 최근 250일 평균·표준편차 기준 (research/newdata)."""
from __future__ import annotations
import json, math, time
import requests


def _size(coin: str, end_ms: int) -> float:
    r = requests.get(f"https://api-pub.bitfinex.com/v2/stats1/pos.size:1m:t{coin}USD:long/hist", params={"limit": 1, "end": end_ms, "sort": -1}, timeout=8)
    r.raise_for_status(); return float(r.json()[0][1])


def state(coin: str, ref_path) -> dict:
    with open(ref_path, encoding="utf-8") as fh: ref = json.load(fh)
    day = int(time.time() // 86400 * 86400 * 1000); now, old = _size(coin, day), _size(coin, day - 30 * 86400000)
    ch = math.log(now / old); z = (ch - ref[coin]["mean"]) / ref[coin]["std"]
    return {"size": now, "chg": now / old - 1, "z": z, "sig": max(-1.0, min(1.0, -z / 2)), "asof": ref["asof"]}
