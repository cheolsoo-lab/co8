"""BTC·ETH 최종 분석 (단일 화면).  실행: streamlit run app.py   ·  예전 전체 화면: streamlit run app_full.py
방향 = 추세(7~90일) + 호흡(4H 연속봉) 앙상블, 크기 = 변동성 맞춤 × 배율, 지지·저항 = 참고 표시(검증상 필터로 쓰면 손해)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data, indicators as ta, robust_live as RL, final as FN

if not hasattr(RL, "triggers"):   # 파일 일부만 바뀐 경우 안내
    st.error("robust_live.py가 예전 버전입니다. 최신 zip의 파일 전체를 폴더에 덮어쓰고, Streamlit을 껐다가(Ctrl+C) 다시 실행하세요.")
    st.stop()

st.set_page_config(page_title="△", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.block-container{padding-top:3.5rem;padding-bottom:3rem;max-width:1000px}"
            "[data-testid=stMetricValue]{font-size:1.3rem}</style>", unsafe_allow_html=True)

COINS = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}
STATE = data.STATE
JOURNAL = STATE / "journal.csv"
JCOLS = ["date", "symbol", "side", "entry", "exit", "qty", "pnl_usdt", "note"]
MIN_NOTIONAL = 5.0
LEV_SET = 3   # 거래소 레버리지 설정값(격리). 실제 위험은 '명목'이 결정, 레버리지는 증거금만 줄임

# ── 내 실전 포지션·자본 저장 (12-11): 서버 파일 + 주소창 두 곳에 저장, 더 최근 값을 씀 ──
import time as _time
from pathlib import Path as _Path
POS_FILE = _Path(__file__).with_name("my_pos.json")
POS_DEFAULT = {"ts": 0.0, "equity": 2000.0, "on": True, "peak": 0.0, "dep_pk": 0.0, "mmax": 3.0, "dep_m": 10.0, "eq_ts": 0.0,   # 고점·최대 배율도 저장 (12-13: 새로 열 때마다 고점이 자본으로 초기화돼 낙폭 바닥이 안 걸리던 문제)
               "BTCUSDT": {"dir": "없음", "q": 0.0, "e": 0.0},
               "ETHUSDT": {"dir": "없음", "q": 0.0, "e": 0.0},   # 12-13: 옛 실제 포지션을 기본값에 두면 저장이 날아갔을 때 그걸로 지시함 → 비움
               "vf": {"sd": "2026-12-10", "sc": 2000.0, "nd": 0.0, "now": 0.0},
               "log": []}   # 12-16: 내 체결 기록 (포지션을 바꿀 때마다 자동) — Gist·파일에만, 주소에는 안 넣음   # 실전 검증판: 시작일·그날 자본·그 뒤 입금−출금·지금 총자산(0=설정 자본)


def _gist():
    """선택: Streamlit Secrets에 GIST_TOKEN·GIST_ID가 있으면 GitHub Gist에도 저장 (재배포·서버 재시작에도 유지)."""
    try:
        tok, gid = st.secrets.get("GIST_TOKEN"), st.secrets.get("GIST_ID")
    except Exception:
        return None
    return (tok, gid) if (tok and gid) else None


def _gist_read():
    g = _gist()
    if not g: return None
    import requests as _rq
    r = _rq.get(f"https://api.github.com/gists/{g[1]}", headers={"Authorization": f"token {g[0]}"}, timeout=5)
    f = r.json().get("files", {}).get("my_pos.json")
    return json.loads(f["content"]) if f else None


def _gist_write(s: dict):
    g = _gist()
    if not g: return
    import requests as _rq
    _rq.patch(f"https://api.github.com/gists/{g[1]}", headers={"Authorization": f"token {g[0]}"}, json={"files": {"my_pos.json": {"content": json.dumps(s, ensure_ascii=False)}}}, timeout=5)


def _pos_load() -> dict:
    """Gist(선택)·파일·주소(?pos=) 중 가장 최근 저장을 씀. 출처와 시각도 기록 (_src, _ts)."""
    s = json.loads(json.dumps(POS_DEFAULT)); cands = []
    try:
        _g = _gist_read()
        if _g: cands.append((_g, "Gist"))
    except Exception:
        pass
    try:
        cands.append((json.loads(POS_FILE.read_text(encoding="utf-8")), "파일"))
    except Exception:
        pass
    try:
        _q = st.query_params.get("pos")
        if _q: cands.append((json.loads(_q), "주소"))
    except Exception:
        pass
    cands = [(c_, n_) for c_, n_ in cands if isinstance(c_, dict)]       # 12-14: ?pos=1 같은 형식 오류로 앱이 멈추지 않게
    s["_found"] = False; s["_ts"] = 0.0; s["_src"] = ""
    def _tsk(d):
        try: return float(d[0].get("ts", 0) or 0)
        except Exception: return 0.0
    for c_, n_ in sorted(cands, key=_tsk):
        try:
            t_ = float(c_.get("ts", 0) or 0)
        except Exception:
            continue
        if t_ <= 0: continue
        s["_found"] = True; s["_ts"] = t_; s["_src"] = n_
        for k_, v_ in c_.items():
            if k_ in s: s[k_] = v_
    return s


def _merge_log(*logs):
    """기록 합치기: (처음 시각, 코인)이 같으면 앞에 준 것(지금 화면 값)이 이김 · 최근 1,000줄."""
    d = {}
    for lg in reversed(logs):
        for x_ in (lg or []):
            if isinstance(x_, dict):
                try: d[(round(float(x_.get("t", 0)), 3), x_.get("s"))] = x_
                except Exception: pass
    return sorted(d.values(), key=lambda x_: float(x_.get("t", 0)))[-1000:]


def _pos_save(s: dict) -> dict:
    s = {k_: v_ for k_, v_ in s.items() if not k_.startswith("_")}; s["ts"] = _time.time()
    _g_ok, _g = True, None                                   # 12-16: 기록은 저장할 때마다 Gist·파일 것과 합침 (서버 재시작·두 화면에서 덮어써 지워지지 않게)
    try:
        _g = _gist_read()
    except Exception:
        _g_ok = False
    try:
        _f = json.loads(POS_FILE.read_text(encoding="utf-8"))
    except Exception:
        _f = None
    s["log"] = _merge_log(s.get("log"), (_g or {}).get("log") if isinstance(_g, dict) else None, (_f or {}).get("log") if isinstance(_f, dict) else None)
    try:
        if _g_ok: _gist_write(s)                               # Gist를 못 읽었으면 이번엔 쓰지 않음 (빈 기록으로 덮지 않게)
    except Exception:
        pass
    try:
        POS_FILE.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    try:
        st.query_params["pos"] = json.dumps({k_: v_ for k_, v_ in s.items() if k_ != "log"}, ensure_ascii=False, separators=(",", ":"))   # 기록은 주소가 너무 길어져서 뺌
    except Exception:
        pass
    return s


if "POS" not in st.session_state:
    st.session_state.POS = _pos_load()
    _P0 = st.session_state.POS
    # 12-14: 저장이 없거나, 즐겨찾기 주소의 옛 값(12시간 넘음)만 있으면 → 확인 전까지 저장도 주문 지시도 막음
    st.session_state["_nf"] = (not _P0.get("_found")) or (_P0.get("_src") == "주소" and _time.time() - float(_P0.get("_ts") or 0) > 12 * 3600)
    st.session_state.setdefault("equity", float(_P0.get("equity", 2000.0)))
    st.session_state.setdefault("pos_on", bool(_P0.get("on", True)))
    st.session_state.setdefault("peak", float(_P0.get("peak") or _P0.get("equity", 2000.0)))
    st.session_state.setdefault("dep_pk", float(_P0.get("dep_pk") or 0.0))
    st.session_state.setdefault("mmax", float(_P0.get("mmax") or 3.0))
    st.session_state.setdefault("plan_dep", float(_P0["dep_m"]) if _P0.get("dep_m") is not None else 10.0)   # 목표 계산용 매달 입금(만원)
    _vf0 = _P0.get("vf") or POS_DEFAULT["vf"]
    try:
        st.session_state.setdefault("vf_sd", pd.Timestamp(_vf0.get("sd") or "2026-12-10").date())
    except Exception:
        st.session_state.setdefault("vf_sd", pd.Timestamp("2026-12-10").date())
    for _k, _d in (("sc", 2000.0), ("nd", 0.0), ("now", 0.0)):
        st.session_state.setdefault(f"vf_{_k}", float(_vf0.get(_k, _d) or _d) if _k != "nd" else float(_vf0.get(_k, 0.0) or 0.0))
    for _s, _v in _P0.items():
        if isinstance(_v, dict) and _s in COINS:
            st.session_state.setdefault(f"pd_{_s}", _v.get("dir", "없음")); st.session_state.setdefault(f"pq_{_s}", float(_v.get("q", 0) or 0)); st.session_state.setdefault(f"pe_{_s}", float(_v.get("e", 0) or 0))
for _k in ("peak", "dep_pk", "mmax", "vf_sd", "vf_sc", "vf_nd", "vf_now", "plan_dep"):   # 12-13: 그 칸이 안 그려진 실행(직접 고르기·오류) 뒤에도 값이 지워지지 않게
    if _k in st.session_state: st.session_state[_k] = st.session_state[_k]
_hdr0 = st.container()                                    # 12-15: 제목·안내를 맨 위에 두고 △ 설정·내 포지션은 그 아래(탭 바로 위)로 — 맨 위 칸이 화면에서 가려지던 문제
if st.session_state.get("_nf"):
    _P0w = st.session_state.POS
    st.warning(("저장된 내 포지션·자본을 찾지 못했습니다 (앱을 새로 올렸거나 서버가 다시 켜지면 생김)." if not _P0w.get("_found")
                else f"즐겨찾기 주소에 남은 {pd.Timestamp(_P0w['_ts'], unit='s', tz='UTC').tz_convert('Asia/Seoul'):%m-%d %H:%M} 값입니다 — 그 뒤에 바뀌었을 수 있음.")
               + " **바로 아래 접힌 '△ 설정'의 자본과 '△ 내 실전 포지션'을 비트겟과 맞춘 뒤 아래 버튼**을 누르세요. 누르기 전엔 주문 지시를 '보류'로 둡니다. "
               "계속 유지하려면 Streamlit Secrets에 GIST_TOKEN·GIST_ID를 넣으세요.")
    if st.button("비트겟과 맞췄음 — 이 값으로 시작", key="nf_ok"):
        st.session_state["_nf"] = False; st.session_state["_log_src"] = "맞춤"; st.rerun()   # 12-16: 맞춤은 체결이 아니라 기록 통계에서 뺌
_pend = st.session_state.pop("_pos_pending", None)       # '카드대로 체결함' 누른 뒤 다음 실행에서 입력칸에 반영
if _pend:
    st.session_state["_log_src"] = "체결함"
    for _s, _v in _pend.items():
        st.session_state[f"pd_{_s}"] = _v["dir"]; st.session_state[f"pq_{_s}"] = float(_v["q"]); st.session_state[f"pe_{_s}"] = float(_v["e"])

with st.expander("△ 설정", expanded=False):
    _eq0 = float(st.session_state.get("equity", 2000.0)); _dp0 = float(st.session_state.get("dep_pk", 0.0) or 0.0)
    if _eq0 - _dp0 > float(st.session_state.get("peak", _eq0) or _eq0):      # 새 고점 → 고점 = 지금 자본, 고점 뒤 입금 0
        st.session_state["peak"] = _eq0; st.session_state["dep_pk"] = 0.0
    bmode = st.radio("배율 정하는 방식", ["자동 — 낙폭 바닥 (권장)", "직접 고르기"], horizontal=True, key="bmode")
    with st.form("cap_form", border=False):            # 12-13: 자본·고점·입금을 한 번에 적용 (따로 고치면 중간에 '새 고점'으로 잘못 잡힘)
        b1, b2, b3 = st.columns(3)
        b1.number_input("선물 계좌 자본 (USDT)", 10.0, 10_000_000.0, step=10.0, key="equity", help="비트겟 선물 계좌 총자산(미실현 포함)")
        if bmode.startswith("자동"):
            b2.number_input("계좌 고점 자본 (USDT)", 10.0, 10_000_000.0, step=10.0, key="peak", help="지금까지 가장 컸던 계좌 자본 (자본이 고점을 넘으면 앱이 자동으로 올림 · 저장됨)")
            b3.number_input("고점 뒤 넣은 돈 (USDT)", 0.0, 10_000_000.0, step=10.0, key="dep_pk", help="고점을 찍은 뒤 새로 입금한 금액 — 입금은 수익이 아니라서 낙폭 계산에서 뺌 (출금했으면 고점을 그만큼 낮추기)")
        _cap_ok = st.form_submit_button("자본 적용", help="입금했으면 자본과 '고점 뒤 넣은 돈'을 함께 고친 뒤 한 번에 적용 · 값이 같아도 누르면 '확인함'으로 기록")
    equity = float(st.session_state["equity"])
    if bmode.startswith("자동"):
        peak = float(st.session_state.get("peak", equity)); dep_pk = float(st.session_state.get("dep_pk", 0.0))
        mmax = st.select_slider("최대 배율", options=[2.0, 3.0, 4.0, 5.0, 6.0], key="mmax", help="기본 3 · 안전하게는 2 (12-27 토론: 근거 탭 '네 에이전트 토론'). △ 내 수익의 실전 검증판이 '통과'면 4까지, 5는 4로 60일 더 확인한 뒤 (12-23: 앞으로 수익이 과거의 절반이면 3년 중앙 3배율 ×3.0 · 4배율 ×2.7 · 5배율 ×2.2로 높일수록 나빠짐)")
        _base = max(equity - dep_pk, 0.0); peak = max(peak, _base); dd_now = 1 - _base / peak if peak > 0 else 0.0
        mult = round(float(mmax * np.clip((1 - dd_now - 0.5) / (0.5 * max(1 - dd_now, 1e-9)), 0, 1)), 1)
        st.caption(("지금이 고점" if dd_now < 0.005 else f"고점 대비 −{dd_now:.0%}") + f" → **이번 배율 {mult:g}** (최대 {mmax:g} · 고점에서 최대, −20%면 {mmax * 0.75:.1f}, −40%면 {mmax / 3:.1f}, −50%면 0 · 같은 규칙: 배율 = 최대 × (지금 − 고점의 절반) ÷ 지금의 절반)")
    else:
        mult = st.select_slider("배율 (1.5 기본 · 4~6은 성장 크지만 낙폭 −45~−60%)", options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0], value=1.5, key="mult")
    LEV_SET, MARGIN = (3, "격리") if mult <= 2 else (10, "교차")
    NCAP = 2.5 * equity if MARGIN == "교차" else 0.45 * LEV_SET * equity   # 코인당 명목 상한 (교차: 두 코인 합 자본의 5배 / 격리: 증거금 합이 자본의 90%를 넘지 않게)
    if mult > 2: st.caption(f"배율 {mult:g} → 거래소는 **교차 증거금 · 레버리지 10배**로 설정 (명목 합이 자본의 5배를 넘지 않게 앱이 자름)")
    order = st.radio("주문 방식 (시장가는 배율 3에서 연 −18%p · 배율 6에서 −67%p)", ["지정가 (Post-only, 메이커) — 권장", "시장가 (테이커)"], horizontal=True, key="order",
                     help="지정가가 30분 안 채워지면 새 호가로 다시 지정가, 그래도 안 되면 다음 마감에 따라잡기. 주문 25%가 안 채워질 때 시장가로 바꾸면 배율 3에서 연 −8%p, 기다리면 ±0 (research/exec_fill.py)")
    mtf_on = st.checkbox("흐름 정렬 역가중 (기본·권장) — 주봉·일봉·4시간이 모두 같으면 ½, 4시간만 먼저 돌면 1.5배", True, key="mtf_on")
    shape_on = st.checkbox("두 달 모양 반반 (실험·비권장) — 켜면 낙폭 −35% → −63%", False, key="shape_on")
    trap_on = st.checkbox("베어트랩 추가 (실험) — 도움이 우연 범위", False, key="trap_on")
    flow_on = st.checkbox("돈의 흐름 주머니 (기본) — 테더·코인베이스 프리미엄 쪽으로 최대 ½ 추가", True, key="flow_on")
    ex_on = st.checkbox("거래소 순유출 주머니 (시험) — 과거 성적은 좋지만 거래소 내부 이동이 섞여 지금 값이 튐, 켜지 않기", False, key="ex_on")
    val_on = st.checkbox("가치 구간 보정 (시험 · 다음 채택 1순위) — 깊은 바닥에서 숏을 줄임", False, key="val_on")
    bot_on = st.checkbox("바닥 확인 롱 (시험) — 도움이 우연 범위", False, key="bot_on")
    trail_on = st.checkbox("추적 부분익절 (기본·권장) — 최고점에서 2ATR 되돌리면 절반 익절", True, key="trail_on")
    wave_on = st.checkbox("파동 국면 크기 (기본) — 새 파동 방향 2배·반대 ¼", True, key="wave_on")
    st.caption("△ 지금 체크된 5가지(역가중·흐름·익절·파동 + 4시간 추세)가 기본입니다 — 12-27에 항목마다 켜고 꺼서 다시 확인 (근거 탭 '설정 점검'). 매매 탭의 '며칠 보유'·'길게 보유'는 보유 기간 안내이고, 여기 설정과는 상관없습니다.")
    mode = st.radio("매매 방식 (하나만 고르기 — 둘은 보는 기간이 달라 서로 다른 말을 할 수 있음)",
                    ["4시간 추세 — 롱·숏 모두 (기본·권장, 낙폭 작음)", "롱 전용 장기 — 일봉으로 롱만 (비권장, 2022년부터 거의 못 벎)"], key="mode")
    _qp = st.query_params
    def _qf(k_):
        try:
            return float(_qp.get(k_, 0) or 0)
        except Exception:
            return 0.0
    st.markdown("**수익판** — 이 날부터 앱대로 했다면")
    _c2 = st.columns(3)
    _today = pd.Timestamp.now(tz="Asia/Seoul").normalize()
    try:
        _sd0 = pd.Timestamp(_qp.get("sd")).date() if _qp.get("sd") else (_today - pd.Timedelta(days=30)).date()
    except Exception:
        _sd0 = (_today - pd.Timedelta(days=30)).date()
    _sdmin = (_today - pd.Timedelta(days=170)).date()
    s_date = _c2[0].date_input("시작일 (최근 170일 안)", max(_sd0, _sdmin), min_value=_sdmin, max_value=_today.date(), key="s_date")
    s_cap = _c2[1].number_input("시작 자본 (USDT)", 1.0, 10_000_000.0, (_qf("sc") or float(equity)), 10.0, key="s_cap")
    s_mon = _c2[2].number_input("매달 추가 입금 (USDT)", 0.0, 1_000_000.0, (_qf("sm") if _qp.get("sm") is not None else 70.0), 10.0, key="s_mon")
    _new2 = {"sd": str(s_date), "sc": f"{s_cap:g}", "sm": f"{s_mon:g}"}
    if any(_qp.get(k_) != v_ for k_, v_ in _new2.items()):
        try:
            _qp.update(_new2)
        except Exception:
            pass
_STEP0 = {"BTCUSDT": 0.0001, "ETHUSDT": 0.01}
_ptxt = lambda s_, n_: (f"{n_} 없음" if st.session_state.get(f"pd_{s_}", "없음") == "없음" or float(st.session_state.get(f"pq_{s_}", 0) or 0) <= 0
                        else f"{n_} {st.session_state[f'pd_{s_}']} {float(st.session_state[f'pq_{s_}']):g} @{float(st.session_state.get(f'pe_{s_}', 0) or 0):,.2f}")
_svt = float(st.session_state.POS.get("ts") or st.session_state.POS.get("_ts") or 0)
with st.expander("△ 내 실전 포지션 — " + " · ".join(_ptxt(s_, n_) for s_, n_ in COINS.items()) + (f" · 저장 {pd.Timestamp(_svt, unit='s', tz='UTC').tz_convert('Asia/Seoul'):%m-%d %H:%M}" if _svt > 0 else " · 저장 없음"), expanded=False):
    # 12-23: 한 칸 고칠 때마다 앱이 다시 돌고 창이 닫히던 문제 → 묶음 입력(form). 방향·수량·평단을 다 쓴 뒤 '적용'을 눌러야 반영·저장
    #        (Enter를 눌러도 저장되지 않게 enter_to_submit=False — 적용 버튼으로만 저장)
    if st.session_state.pop("_px_reset", False):
        for _s in COINS: st.session_state[f"px_{_s}"] = 0.0
    with st.form("pos_form", border=False, enter_to_submit=False):
        pos_on = st.checkbox("내 포지션 기준으로 '지금 할 일' 계산 (끄면 앱 카드를 그대로 따랐다고 가정)", key="pos_on")
        for _s, _n in COINS.items():
            _c = st.columns([1.4, 1, 1, 1])
            _c[0].radio(f"{_n} 방향", ["없음", "롱", "숏"], horizontal=True, key=f"pd_{_s}")
            _c[1].number_input(f"{_n} 수량", 0.0, 1_000_000.0, step=_STEP0[_s], format="%.4f" if _s == "BTCUSDT" else "%.2f", key=f"pq_{_s}")
            _c[2].number_input(f"{_n} 평단", 0.0, 100_000_000.0, step=1.0 if _s == "BTCUSDT" else 0.01, format="%.1f" if _s == "BTCUSDT" else "%.2f", key=f"pe_{_s}")
            _c[3].number_input(f"{_n} 줄인·닫은 가격 (선택)", 0.0, 100_000_000.0, step=1.0 if _s == "BTCUSDT" else 0.01, format="%.1f" if _s == "BTCUSDT" else "%.2f", key=f"px_{_s}", help="손익 계산용. 줄이거나 닫거나 뒤집었을 때 실제 체결가를 넣으면 정확해짐. 0이면 '적용'을 누른 때의 시세로 계산")
        _pos_ok = st.form_submit_button("적용 — 이 값으로 저장", type="primary", width="stretch")
    st.caption("방향·수량·평단을 모두 고친 뒤 **'적용'**을 눌러야 저장되고 '지금 할 일'에 반영됩니다 (누르기 전엔 앱이 다시 돌지 않음 · 적용 안 하고 나가면 고친 값은 버려짐). "
               "거래소 포지션 화면의 수량·평단을 그대로 넣으면 됩니다. 카드대로 주문한 뒤엔 카드 아래 '카드대로 체결함'을 누르면 수량·평단이 자동으로 바뀝니다.")
_Pn = {"equity": float(equity), "on": bool(pos_on), "peak": float(st.session_state.get("peak", equity) or equity), "dep_pk": float(st.session_state.get("dep_pk", 0.0) or 0.0), "mmax": float(st.session_state.get("mmax", 3.0) or 3.0), "dep_m": float(st.session_state.get("plan_dep", 10.0)),
       **{_s: {"dir": st.session_state[f"pd_{_s}"], "q": float(st.session_state[f"pq_{_s}"]), "e": float(st.session_state[f"pe_{_s}"])} for _s in COINS}}
_Pn["eq_ts"] = _time.time() if (_cap_ok or float(st.session_state.POS.get("equity", -1)) != float(equity)) else float(st.session_state.POS.get("eq_ts") or 0.0)   # 자본 마지막으로 고친 때 (0 = 기록 없음)
_old = st.session_state.POS
_key = lambda d_: (d_.get("dir"), round(float(d_.get("q", 0) or 0), 6), round(float(d_.get("e", 0) or 0), 4)) if isinstance(d_, dict) else None
_chg = [s_ for s_ in COINS if _key(_old.get(s_)) is not None and _key(_old.get(s_)) != _key(_Pn[s_])]
if _chg and not st.session_state.get("_nf"):                   # 12-16: 포지션을 바꿀 때마다 자동 기록 (직접 입력은 2분 안 연속 수정을 한 줄로)
    _fpx = st.session_state.pop("_fill_px", None) or {s_: float(st.session_state.get(f"px_{s_}", 0) or 0) for s_ in COINS}; st.session_state["_px_reset"] = True      # 12-29: 체결가 (내 실전 손익용)
    _src = st.session_state.pop("_log_src", "직접 입력"); _lg = [dict(x_) for x_ in (_old.get("log") or []) if isinstance(x_, dict)][-999:]; _tn = _time.time()
    for s_ in _chg:
        _o, _n = _old.get(s_) or {}, _Pn[s_]
        _sx = "평단 수정" if (_src == "직접 입력" and _o.get("dir") == _n["dir"] and abs(float(_o.get("q", 0) or 0) - _n["q"]) < 1e-12) else _src
        _last = _lg[-1] if _lg else None
        if _sx in ("직접 입력", "평단 수정") and _last and _last.get("s") == s_ and _last.get("src") in ("직접 입력", "평단 수정") and _tn - float(_last.get("t2", _last.get("t", 0))) < 120:
            if _fpx.get(s_): _last["px"] = _fpx[s_]
            _last["to"] = _n; _last["t2"] = _tn                    # 2분 안 연속 수정은 한 줄 (처음 시각 t는 그대로 → 저장 때 합치기 열쇠)
            _last["del"] = _key(_last.get("from")) == _key(_n)        # 고쳤다가 되돌렸으면 지운 줄로 표시
        else:
            _lg.append({"t": _tn, "t2": _tn, "s": s_, "from": _o, "to": _n, "src": _sx, **({"px": _fpx[s_]} if _fpx.get(s_) else {})})
    _Pn["log"] = _lg
else:
    st.session_state.pop("_log_src", None)
if not st.session_state.get("_nf") and any(st.session_state.POS.get(k_) != v_ for k_, v_ in _Pn.items()):
    st.session_state.POS = _pos_save({**st.session_state.POS, **_Pn})
if _pos_ok:                                                    # 12-23: 적용 결과를 알림으로 (창이 닫혀도 보이게)
    _warn = [f"{n_}: 방향은 {_Pn[s_]['dir']}인데 수량 0 → '없음'으로 계산" for s_, n_ in COINS.items() if _Pn[s_]["dir"] != "없음" and _Pn[s_]["q"] <= 0]
    _warn += [f"{n_}: 방향 {_Pn[s_]['dir']} · 평단 0 → 평단을 넣어 주세요" for s_, n_ in COINS.items() if _Pn[s_]["dir"] != "없음" and _Pn[s_]["q"] > 0 and _Pn[s_]["e"] <= 0]
    _warn += [f"{n_}: 방향이 '없음'이라 수량 {_Pn[s_]['q']:g}은 무시" for s_, n_ in COINS.items() if _Pn[s_]["dir"] == "없음" and _Pn[s_]["q"] > 0]
    _sum = " · ".join(_ptxt(s_, n_) for s_, n_ in COINS.items())
    if st.session_state.get("_nf"):
        st.toast(f"입력은 반영됨 ({_sum}) — 아직 저장 전입니다. 맨 위 '비트겟과 맞췄음'을 눌러야 저장됩니다.", icon="⚠️")
    else:
        st.toast(f"내 포지션 저장됨 — {_sum}", icon="✅")
    for _w in _warn:
        st.toast(_w, icon="⚠️")
MY = {}
if pos_on:
    for _s in COINS:
        _p = _Pn[_s]; _sg = {"롱": 1.0, "숏": -1.0}.get(_p["dir"], 0.0)
        MY[_s] = (_sg * _p["q"] if _p["q"] > 0 else 0.0, (_p["e"] or None) if _sg != 0 and _p["q"] > 0 else None)

SWING = mode.startswith("롱 전용")
MAKER = order.startswith("지정가")
MTF = bool(mtf_on)
SHAPE = bool(shape_on) and not SWING
TRAP = bool(trap_on) and not SWING
WAVE = bool(wave_on) and not SWING
FLOW = bool(flow_on) and not SWING
TRAIL = bool(trail_on) and not SWING
EXCH = bool(ex_on) and not SWING
VALUE = bool(val_on) and not SWING
BOT = bool(bot_on) and not SWING
import cycle_live as CYv
CYS = CYv.state()
WP = False   # 횡보면 ½: 11년 확인(2015~2021 처음 보는 기간)에서 나빠져 옵션 삭제 (cosmos.py · macro.py)


@st.cache_data(ttl=3600, show_spinner=False)
def _hz_table():
    """기간별 전망 표 (state/horizon.json · 12-19) — 없으면 None."""
    try:
        with open(STATE / "horizon.json", encoding="utf-8") as _fh:
            return json.load(_fh)
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner="4H 봉 읽는 중…")
def load(symbol: str, slot: str = ""):      # slot = 지금 4H 칸 → 마감 직후엔 캐시를 기다리지 않고 바로 새 봉 (12-13: 최대 10분 늦던 문제)
    df = data.drop_unclosed(data.fetch_candles(symbol, "4H", 1600), "4H")   # 주봉 26주 추세용 여유
    v = RL.one(df)
    v["src"] = data.SOURCE.get((symbol, "4H"), "Bitget")
    try:
        import wave_live as WL
        v["wave"] = WL.state(df); v["wave_prev"] = WL.state(df.iloc[:-1]); v["f53"] = [f for f in (WL.fate53(df, 4.0), WL.fate53(df, 8.0)) if f]
    except Exception:
        v["wave"] = v["wave_prev"] = None; v["f53"] = []; v.setdefault("fail", []).append("파동")
    try:
        import cosmos_live as CL
        v["er"] = CL.er_state(df); v["er_prev"] = CL.er_state(df.iloc[:-1])
    except Exception:
        v["er"] = v["er_prev"] = None
    try:
        import structure_live as STR
        v["struct"] = STR.state(df)
    except Exception:
        v["struct"] = None
    try:
        import style_live as SY0
        v["style_rg"] = SY0.regime(df)                                        # 12-24: 국면 (안내용)
    except Exception:
        v["style_rg"] = None
    v["pos_prev"] = RL.one(df.iloc[:-1])["pos"]
    try:
        import trade_live as TL0
        v["trail"] = TL0.trail_state(df); v["trail_prev"] = TL0.trail_state(df.iloc[:-1])
    except Exception:
        v["trail"] = v["trail_prev"] = None; v.setdefault("fail", []).append("추적 익절")
    try:
        import mtf_live as ML
        v["mtf"] = ML.state(df)
    except Exception:
        v["mtf"] = None; v.setdefault("fail", []).append("흐름 정렬")
    try:
        import novel as N0
        r0 = np.concatenate([[0.0], np.diff(np.log(df["close"].to_numpy(float)))]); v["cap"] = float(min(N0.TV / N0.sigma(r0)[-1], N0.LMAX))
    except Exception:
        v["cap"] = 0.0; v.setdefault("fail", []).append("돈의 흐름")
    F = FN.frame(df)
    v.update({"atr": float(F["atr"][-1]), "res": float(F["res"][-1]), "sup": float(F["sup"][-1]), "trig": RL.triggers(df)})
    try:
        import beartrap as BT, novel as N_
        sg, _, stt = BT.signal(df)
        r_ = np.concatenate([[0.0], np.diff(np.log(df["close"].to_numpy(float)))])
        stt.update({"active": float(sg[-1]), "cap": float(min(N_.TV / N_.sigma(r_)[-1], N_.LMAX))})
        v["trap"] = stt
    except Exception:
        v["trap"] = None
    try:
        import adaptive as AD, precision as PR_, novel as N2, fakes as FK
        F2 = PR_.coin_frame(df)
        g = int(AD.regimes(F2)[-1]); v["regime"] = AD.REG[g] if g >= 0 else None
        base = N2.band(F2["d"] * F2["cap"], 0.15); x = PR_.pnl(base, F2, 0.0003); n_ = len(x)
        segs = FK.segments(base); open_ = segs and segs[-1][2] == n_ and np.sign(base[-1]) != 0
        done = segs[:-1] if open_ else segs
        rets = [float(np.prod(1 + x[a + 1:b + 1]) - 1) for _, a, b in done]
        streak = 0
        for r_ in reversed(rets):
            if r_ <= 0: streak += 1
            else: break
        v["fake_streak"] = streak
        v["open_ret"] = float(np.prod(1 + x[segs[-1][1] + 1:]) - 1) if open_ else None
    except Exception:
        v["regime"] = v.get("regime"); v["fake_streak"] = None; v["open_ret"] = None
    return df.iloc[-120:], v


def load_shape(symbol: str):
    return _load_shape(symbol)


@st.cache_data(ttl=1800, show_spinner="일봉 모양 읽는 중…")
def _load_shape(symbol: str):
    import shape_model as SM
    df = data.drop_unclosed(data.fetch_candles(symbol, "1D", 400), "1D")
    return SM.state(df)


@st.cache_data(ttl=3600, show_spinner=False)
def fear_greed():
    try:
        import requests
        d = requests.get("https://api.alternative.me/fng/", params={"limit": 2, "format": "json"}, timeout=10).json()["data"]
        return int(d[0]["value"]), d[0]["value_classification"], int(d[1]["value"])
    except Exception:
        return None


@st.cache_data(ttl=20, show_spinner=False)
def live_px(symbol: str):
    try:
        t = data.ticker(symbol); return float(t["lastPr"]), float(t["bidPr"]), float(t["askPr"])
    except Exception:
        return None


STEP = {"BTCUSDT": 0.0001, "ETHUSDT": 0.01}   # 비트겟 최소 주문 단위(수량)


MIN_TARGET = 0.5   # 이보다 작은 목표(USDT)만 '방향 없음' → 관망
HOLD_BAND = 0.30  # 같은 방향이고 목표와 차이가 지금 수량의 30% 미만이면 그대로 (12-13 research/band_test.py: 2016~ 연수익 +92%→+95%, 11년 중 9년 같거나 나음,
                  # 체결 월 218→56회 — 자본이 커지면 수량을 지금 가격으로 바꿀 때 생기는 0.0001 BTC급 조정이 전체 할 일의 72%였음)
def held(ref: float, tgt: float) -> float:
    return ref if (ref and tgt and np.sign(ref) == np.sign(tgt) and abs(tgt - ref) < HOLD_BAND * abs(ref)) else tgt
SIZE_FLOOR = 0.25  # 약한 신호의 수익 극대화 크기 = 앱 보통 크기의 ¼ (12-10 검증: ¼까지는 같은 낙폭 연수익 그대로, ½부터 줄어듦)
TYP_POS = {"BTCUSDT": 0.1402, "ETHUSDT": 0.1024}   # 앱 보통 포지션 크기 (|pos| 중앙, 2016~2026)


def sfloor(notional: float, k: float, sym: str) -> float:
    """방향은 있는데 목표가 보통 크기의 ¼보다 작으면 ¼로 올림 (관망으로 거르지 않음). 0.5 USDT 미만은 방향 없음."""
    if abs(notional) < MIN_TARGET:
        return 0.0
    return float(np.sign(notional) * max(abs(notional), SIZE_FLOOR * TYP_POS.get(sym, 0.12) * k))


def qty(notional: float, price: float, step: float) -> float:
    """주문 가능한 수량(부호 포함): 거래소 단위로 반올림. 거래소 최소 주문(5 USDT·최소 단위)보다 작으면 그 최소로
    (자본이 아주 작을 때만 해당 — 보통은 sfloor가 먼저 ¼ 크기로 올림). 목표가 0.5 USDT 미만일 때만 0."""
    notional = float(np.clip(notional, -NCAP, NCAP)) if "NCAP" in globals() else notional
    if abs(notional) < MIN_TARGET:
        return 0.0
    q = round(abs(notional) / price / step) * step
    q_min = max(step, np.ceil(MIN_NOTIONAL / price / step - 1e-9) * step)
    return float(np.sign(notional) * round(max(q, q_min) / step) * step)


def todo(cur: float, tgt: float, price: float, step: float, nm: str) -> str:
    """현재 수량 → 목표 수량: 할 일 (수량은 거래소 단위로 반올림된 값)."""
    cur, tgt = qty(cur, price, step), qty(tgt, price, step)
    side = lambda x: "롱" if x > 0 else "숏"
    f = lambda x: f"{abs(x):.{max(0, -int(np.floor(np.log10(step))))}f} {nm}"
    if cur == 0 and tgt == 0: return "없음 (관망)"
    if cur == 0: return f"{side(tgt)} 진입 {f(tgt)}"
    if tgt == 0: return f"{side(cur)} 청산"
    if np.sign(cur) != np.sign(tgt): return f"{side(cur)} 청산 → {side(tgt)} {f(tgt)} 진입"
    if abs(tgt - cur) < step / 2: return "유지"
    return f"{side(cur)} {'늘리기' if abs(tgt) > abs(cur) else '줄이기'} → {f(tgt)}"


def chart(df, v):
    fig = go.Figure(go.Candlestick(x=df.index.tz_convert("Asia/Seoul"), open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                   increasing_line_color="#2e9e5b", decreasing_line_color="#d64545", name=""))
    stv = v.get("struct")
    if stv:
        lo_, hi_ = float(df["low"].min()), float(df["high"].max()); pad = 0.15 * (hi_ - lo_)
        z0, z1 = stv["s3"]["zone"]
        if stv["s3"]["r"] < 0.7: fig.add_hrect(y0=min(z0, z1), y1=max(z0, z1), fillcolor="#2e9e5b", opacity=0.08, line_width=0, annotation_text="받침 구역", annotation_position="top right")
        _k = 0
        for x in stv["levels"]:
            if x["role"] != "방아쇠" or not (lo_ - pad <= x["price"] <= hi_ + pad): continue
            strong = x["kind"] in ("origin", "pw", "eq", "extreme")
            fig.add_hline(y=x["price"], line_dash="dash" if strong else "dot", line_width=1.6 if strong else 0.8, line_color="#b45309" if strong else "#9ca3af",
                          annotation_text=f"{x['what'].split(' · ')[0].split(' (')[0]} {x['price']:,.1f}" if strong else "", annotation_position=("bottom left", "top right")[_k % 2])
            _k += strong
        for t in stv.get("trend_lines", []):
            if t["x0"] >= df.index[0] and lo_ - pad <= t["y1"] <= hi_ + pad:
                fig.add_trace(go.Scatter(x=[t["x0"].tz_convert("Asia/Seoul"), t["x1"].tz_convert("Asia/Seoul")], y=[t["y0"], t["y1"]], mode="lines", line=dict(color="#9ca3af", width=1, dash="dot"), hoverinfo="skip"))
    else:
        for lv, nm, col in ((v["res"], "저항", "#d64545"), (v["sup"], "지지", "#2e9e5b")):
            if np.isfinite(lv):
                fig.add_hline(y=lv, line_dash="dot", line_color=col, annotation_text=f"{nm} {lv:,.1f}", annotation_position="top left")
    fig.update_layout(height=320, margin=dict(l=5, r=5, t=10, b=5), xaxis_rangeslider_visible=False, showlegend=False)
    return fig


@st.cache_data(ttl=1800, show_spinner="일봉 읽는 중…")
def load_swing(symbol: str):
    import swing_live as SL
    df = data.drop_unclosed(data.fetch_candles(symbol, "1D", 500), "1D")
    return df.iloc[-240:], SL.state(df)


def chart_swing(df, v):
    fig = go.Figure(go.Candlestick(x=df.index.tz_convert("Asia/Seoul"), open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                   increasing_line_color="#2e9e5b", decreasing_line_color="#d64545", name=""))
    fig.add_hline(y=v["hi20"], line_dash="dot", line_color="#2e9e5b", annotation_text=f"20일 최고 {v['hi20']:,.1f} (넘으면 돌파 롱)", annotation_position="top left")
    fig.add_hline(y=v["lo50"], line_dash="dot", line_color="#d64545", annotation_text=f"50일 최저 {v['lo50']:,.1f}", annotation_position="bottom left")
    fig.update_layout(height=320, margin=dict(l=5, r=5, t=10, b=5), xaxis_rangeslider_visible=False, showlegend=False)
    return fig


def render_journal(box=None):
    with (box or st).expander("△ 매매 일지", expanded=False):
        j = pd.read_csv(JOURNAL, encoding="utf-8") if JOURNAL.exists() else pd.DataFrame(columns=JCOLS)
        with st.form("jform", clear_on_submit=True):
            f1, f2, f3, f4 = st.columns(4)
            s_ = f1.selectbox("코인", list(COINS.values())); sd = f2.selectbox("방향", ["롱", "숏", "모의 롱", "모의 숏"])
            en = f3.number_input("진입가", 0.0, step=1.0); ex = f4.number_input("청산가", 0.0, step=1.0)
            g1, g2 = st.columns(2)
            q = g1.number_input("수량(코인)", 0.0, format="%.4f"); note = g2.text_input("메모")
            if st.form_submit_button("기록"):
                sign = 1 if "롱" in sd else -1
                pnl = sign * (ex - en) * q if ex > 0 else 0.0
                j = pd.concat([j, pd.DataFrame([[pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M"), s_, sd, en, ex, q, round(pnl, 4), note]], columns=JCOLS)])
                j.to_csv(JOURNAL, index=False, encoding="utf-8")
        if len(j):
            st.dataframe(j.tail(20), hide_index=True, width="stretch")
            st.caption(f"누적 손익 {j['pnl_usdt'].sum():+,.2f} USDT · 기록 {len(j)}건")


_hdr0.title("△")
if SWING:
    st.caption("롱 전용 장기 방식: 하루 한 번(일봉 마감 새벽 01시 KST, 아침에 확인하면 됨) → 비중이 바뀌었을 때만 조정. 숏은 하지 않음. 수익을 보장하지 않습니다.")
    for sym, nm in COINS.items():
        try:
            dfs, sv = load_swing(sym)
        except Exception as e:
            st.warning(f"{nm} 일봉 오류: {e}"); continue
        w = sv["weight"]; nt = equity * w / len(COINS)
        n_long = sum(sv["votes"].values())
        st.subheader(f"△ {nm}  ${sv['close']:,.1f}")
        a, b, c_ = st.columns(3)
        a.metric("판정", "관망 (현금)" if w == 0 else f"롱 {w:.0%}", f"12개 규칙 중 {n_long}개 롱 → 0·50·100% 중 {w:.0%}", delta_color="off")
        b.metric("지금 들고 있을 포지션", (f"롱 {nt:,.0f} USDT" if nt >= MIN_NOTIONAL else ("없음" if nt == 0 else "5 USDT 미만 → 없음")),
                 f"레버리지 1배 기준 (최대 2배)", delta_color="off")
        c_.metric("50일 / 200일 수익", f"{sv['ret50']:+.0%} / {sv['ret200']:+.0%}", f"마지막 조정 {sv['last_change'][:10]} ({sv['prev_weight']:.0%}→{w:.0%})", delta_color="off")
        st.caption("롱 규칙: " + ", ".join(k for k, x in sv["votes"].items() if x) + " · 현금 규칙: " + (", ".join(k for k, x in sv["votes"].items() if not x) or "없음"))
        st.plotly_chart(chart_swing(dfs, sv), width="stretch", key=f"sw_{sym}")
    with st.expander("△ 스윙 규칙과 검증 (8년, 2018-07~2026-11)", expanded=False):
        st.markdown("""
- **비중** = 아래 12개 규칙 중 '롱'인 비율 → 3단계(25% 미만 0%, 75% 미만 50%, 그 이상 100%). 하나를 고르지 않고 평균 (과최적 방지). BTC·ETH에 자본 반씩. 조정은 코인당 연 16회 정도.
  반전확인 10·15·20·25·30% (저점에서 그만큼 오르면 롱, 고점에서 그만큼 내리면 현금) · 신고가 돌파 20·50·100일 · 장기방향 50·100·200일 · 방향합의
- **숏은 안 함**: 스윙 기간(몇 주~몇 달)으로 숏을 하면 8년 누적 숏 수익 −42%. 코인은 급락 뒤 급반등이 커서, 느린 규칙이 하락을 확인할 즈음엔 이미 많이 빠진 뒤였음. 만장일치 약세일 때만 숏해도 −12%. **숏은 4시간 모드에서** (5년 숏 부분 연 +4%, 2022년 +7%·2026년 +11%).
- **주의 — 최근 5년(2021-10~)만 보면 연 −3%, 낙폭 −58%** (8년 성적은 2019~2021 상승장 덕분). 같은 5년 4시간 모드는 연 +15%, 낙폭 −20% (펀딩비 반영).

| 8년 검증 (BTC·ETH 반반, 1배) | 연 수익 | 최대 낙폭 | 샤프 (전반/후반) |
|---|---|---|---|
| **스윙 롱만 3단계** | **+42%** | **−55%** | 1.01 (1.26 / 0.68) |
| 같은 것, 펀딩비 연 10% 반영 | +34% | −58% | 0.87 (1.14 / 0.49) |
| 그냥 보유 (선물, 펀딩 반영) | +17% | −78% | 0.57 |
| 그냥 보유 (현물) | +29% | −76% | 0.72 |
| 스윙 ×2 레버리지 | 약 +65% | 약 −81% | 같음 |

- 이득의 대부분은 큰 하락장을 피한 것(2018년 −4% vs 보유 −64%, 2022년 −36% vs −66%). 후반 4년만 보면 그냥 보유와 비슷함.
- 고점·저점은 지나고 나서야 확인됨: 20% 되돌림 확인이면 BTC 상승 스윙 평균 +97% 중 실제 +31%, 스윙의 59%는 손실로 끝남 (큰 스윙 몇 개가 전체 수익).
- 한 번 들어간 뒤 최대 33~45%까지 역행한 적 있음 → 레버리지 2.2배를 넘으면 청산됐을 거래가 있었음. **1배 권장, 최대 2배.**
- 롱만 하는 방식이라 **현물로 해도 됨** → 펀딩비 없음, 청산 없음. 선물로 하면 펀딩비만큼(연 약 8%p) 깎임.
""")
    render_journal()
    st.stop()

_hdr0.caption("4시간 마감(01·05·09·13·17·21시) 뒤 확인 · 마감가로만 실행 (봉 중간 즉시 실행은 11년 검증에서 손해) · 같은 방향이면 목표와 30% 미만 차이는 그대로 · 수익 보장 없음")

def f53_txt(f, sym):
    """5파·3파 판별 한 줄 (wave_live.fate53, 종가 기준)."""
    nm = "중파동" if f["k"] == 4.0 else "대파동"; u = f["s"] > 0; w, o = ("상승", "하락") if u else ("하락", "상승")
    up, dn = ("위", "아래") if u else ("아래", "위"); q = lambda x: f"{x:,.0f}"; br = "넘음" if u else "깸"
    stt = f["state"]
    if stt == "미결":
        return f"{nm} {w} 5파 끝 {q(f['v5'])}로 셈 · 사실은 3파일 확률 {f['p3']:.0%} · {q(f['v5'])} {up} 마감 = 3파 확정(따라가기) · {q(f['v4'])} {dn}는 약한 신호"
    if stt == "3파 확정":
        return f"{nm} {w} '5파' 끝 {q(f['v5'])} {br}({f['ago']}봉 전) → 사실은 3파 · 11년: 뒤 7일 {w} 쪽 평균 5% (맞음 55%)"
    if stt == "대기":
        return f"{nm} {w} 5파 끝 판정({q(f['v4'])} 이탈) 뒤 대기 · {q(f['v5'])} {up} = {w} 재개 / {q(f['v0'])} {dn} = {o} 전환 · 그 사이 신호는 약함"
    if stt == "추세 재개":
        return f"{nm} {w} 5파 끝 판정 뒤 {q(f['v5'])} 다시 {br}({f['ago']}봉 전) → {w} 재개 · 11년: 뒤 7일 {w} 쪽 평균 7% (맞음 59%)"
    return f"{nm} {w} 5파 시작점 {q(f['v0'])} 이탈({f['ago']}봉 전) → {o} 전환 · 11년: 뒤 7일 {o} 쪽 평균 6% (맞음 62%)"


def render_diag(expanded=False, box=None):
    """접속 진단: 어느 시세 서버가 되는지, 어떤 버전으로 돌고 있는지."""
    with (box or st).expander("△ 접속 진단", expanded=expanded):
        if st.button("지금 다시 검사", key="diag_btn"):
            st.cache_data.clear()
        import sys, platform, time as _t, requests as _rq
        tests = [("비트겟 (기본)", "https://api.bitget.com/api/v2/mix/market/ticker", {"symbol": "BTCUSDT", "productType": "USDT-FUTURES"}),
                 ("OKX (1차 대체)", "https://www.okx.com/api/v5/market/ticker", {"instId": "BTC-USDT-SWAP"}),
                 ("코인베이스 (2차 대체)", "https://api.exchange.coinbase.com/products/BTC-USD/ticker", None),
                 ("공포·탐욕 지수", "https://api.alternative.me/fng/", {"limit": 1})]
        out = []
        for nm_, url, p in tests:
            t0 = _t.time()
            try:
                r = _rq.get(url, params=p, timeout=8, headers={"User-Agent": "btceth-app"})
                out.append((nm_, "되는 중" if r.status_code == 200 else f"막힘 (HTTP {r.status_code})", f"{(_t.time() - t0) * 1000:.0f} ms", r.text[:80].replace("\n", " ")))
            except Exception as e:
                out.append((nm_, "접속 실패", "-", str(e)[:80]))
        st.dataframe(pd.DataFrame(out, columns=["시세 서버", "상태", "응답", "내용 앞부분"]), hide_index=True, width="stretch")
        used = {COINS[s]: (rows[s][1].get("src", "?") if s in rows else "불러오기 실패") for s in COINS}
        st.caption("지금 화면에 쓴 시세: " + " · ".join(f"{k} {v_}" for k, v_ in used.items()))
        import importlib.metadata as _md
        vers = []
        for pk in ("streamlit", "pandas", "numpy", "plotly", "scikit-learn", "scipy", "requests"):
            try: vers.append(f"{pk} {_md.version(pk)}")
            except Exception: vers.append(f"{pk} 없음")
        st.caption(f"파이썬 {platform.python_version()} · " + " · ".join(vers))
        st.caption("셋 다 '막힘'이면 그 서버에서 시세를 못 받는 것 → 내 PC에서 실행. 하나라도 '되는 중'이면 자동으로 그걸 씀.")


rows = {}
errs = {}
for sym, nm in COINS.items():
    try:
        rows[sym] = load(sym, str((pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=20)).floor("4h")))
        if rows[sym][1].get("fail"): load.clear()                          # 12-14: 실패한 계산을 10분 캐시하면 '새로고침'이 소용없음
    except Exception as e:
        errs[nm] = str(e)
        st.warning(f"{nm} 데이터 오류: {e}")
if errs:
    render_diag(expanded=True)
_alt = {COINS[s]: rows[s][1].get("src", "") for s in rows if not str(rows[s][1].get("src", "Bitget")).startswith("Bitget")}
if _alt:
    st.caption("시세 대체 · " + " · ".join(f"{k} {v_.split(' (')[0]}" for k, v_ in _alt.items()) + " (비트겟 막힘)")
tab_trade, tab_gain, tab_info = st.tabs(["△ 매매", "△ 내 수익", "△ 근거·검증"])
tab_info.markdown("**△ 참고 지표**")

@st.cache_data(ttl=3600, show_spinner="일봉(거시) 읽는 중…")
def load_macro(symbol: str):
    import macro_live as MCL
    dd = data.drop_unclosed(data.fetch_candles(symbol, "1D", 700), "1D")
    return MCL.state(dd)


MAC = {}
for _s, _n in COINS.items():
    try:
        MAC[_n] = load_macro(_s)
    except Exception:
        MAC[_n] = None
@st.cache_data(ttl=3600, show_spinner=False)
def load_dom():
    import dominance_live as DL
    return DL.state()


try:
    DOM = load_dom()
except Exception:
    DOM = None
@st.cache_data(ttl=1800, show_spinner="돈의 흐름 읽는 중…")
def load_flow(slot: str = ""):      # 12-23: slot = 지금 4H 칸 → 09·21시 마감 직후 최대 30분 옛 흐름 값을 쓰던 문제
    import flow_live as FLv
    return FLv.state()


_slot4 = lambda: str((pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=20)).floor("4h"))
try:
    FLW = load_flow(_slot4())
    _f_end = min(FLW[c_]["series"].index[-1] for c_ in ("BTC", "ETH")) + pd.Timedelta(hours=6)
    if _f_end < (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=1)).floor("6h"):      # 방금 끝난 6시간 봉이 아직 안 올라옴 → 다음 새로고침 때 다시 받음
        load_flow.clear()
        tab_trade.caption(f"△ 돈의 흐름 자료가 {_f_end.tz_convert('Asia/Seoul'):%m-%d %H:%M} 것까지만 있음 — 1~2분 뒤 새로고침하면 목표가 조금 바뀔 수 있습니다")
except Exception:
    FLW = None
if FLW:
    import flow_live as FLv
    _sc = np.mean([FLW[c]["score"] for c in ("BTC", "ETH")])
    tab_info.caption(f"돈의 흐름 {FLv.label(_sc)} · 테더 {FLW['usdt']:.4f} ({FLW['usdt_z']:+.1f}σ) · 코인베이스 프리미엄 BTC {FLW['BTC']['prem3']:+.2%} ({FLW['BTC']['prem_z']:+.1f}σ) · "
               f"ETH {FLW['ETH']['prem3']:+.2%} ({FLW['ETH']['prem_z']:+.1f}σ)" + (" — 크기에 반영" if FLOW else " — 설정에서 꺼짐"))
@st.cache_data(ttl=6 * 3600, show_spinner="거래소 입출금 읽는 중…")
def load_onchain():
    import onchain_live as OCv
    return OCv.state()


try:
    OCH = load_onchain()
except Exception:
    OCH = None
if OCH:
    tab_info.caption("거래소 30일 입출금(유통량 대비) · " + " · ".join(f"{c_} {'순유출' if OCH[c_]['pct30'] < 0 else '순입금'} {abs(OCH[c_]['pct30']):.2f}% ({OCH[c_]['z']:+.1f}σ)" for c_ in ("BTC", "ETH"))
                     + f" · {OCH['BTC']['t']} 기준" + (" — 크기에 반영" if EXCH else " — 표시만 (설정에서 켤 수 있음)"))
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_rp(coin: str):
    import value_live as VLv
    r = VLv.fetch_rp(coin)
    if r is None:
        raise RuntimeError("실현가 API 실패")   # 실패는 캐시하지 않음 (다음 접속 때 다시 시도)
    return r


import value_live as VLv
VAL = {}
for _s, _n in COINS.items():
    if _s in rows:
        try:
            _rp = load_rp(_n)
        except Exception:
            _rp = None
        VAL[_n] = VLv.state(_n, rows[_s][0], _rp)
@st.cache_data(ttl=3600, show_spinner=False)
def load_d1(symbol: str):
    return data.drop_unclosed(data.fetch_candles(symbol, "1D", 400), "1D")


import bottom_live as BLv
BOTS = {}
for _s, _n in COINS.items():
    if _s in rows:
        try:
            _d1 = load_d1(_s)
        except Exception:
            _d1 = None
        BOTS[_n] = BLv.state(_n, rows[_s][0], _d1, VAL[_n]["rp"] if VAL.get(_n) else None)
if any(VAL.values()):
    tab_info.caption("가치 구간 (MVRV = 어제 종가 ÷ 실현가) · " + " · ".join(f"{n_} {s_['mvrv']:.2f} (실현가 {s_['rp']:,.0f}, {s_['src']})" for n_, s_ in VAL.items() if s_)
                     + (" — 숏 줄임·가치 롱에 반영" if VALUE else " — 표시만 (설정에서 켤 수 있음)"))
tab_info.caption(f"반감기 사이클: {CYS['halving']} 반감기 뒤 {CYS['days']}일 · {CYS['name']} · 다음 반감기 {CYS['next']} 무렵 · 이 국면 앱 역사 샤프 {CYv.SHARPE[CYS['phase']]:.2f}"
                 + " — 표시만 (국면별 크기 조절은 교차 검토에서 기각)")
_fg = fear_greed()
_top = []
if any(MAC.values()):
    _top.append("거시 " + " · ".join(f"{n} {m['label']}" for n, m in MAC.items() if m))
if _fg:
    _kr = {"Extreme Fear": "극단 공포", "Fear": "공포", "Neutral": "중립", "Greed": "탐욕", "Extreme Greed": "극단 탐욕"}.get(_fg[1], _fg[1])
    _top.append(f"공포·탐욕 {_fg[0]} {_kr}")
if _top:
    tab_info.caption(" │ ".join(_top) + " — 참고 (매매엔 안 씀)")
# 배지 색: (배경, 테두리, 왼쪽 강조선·글자색, 표시) — 은은한 바탕 + 진한 글자
BADGE = {"롱": ("#f0f8f3", "#d3eadb", "#1f7a45", "롱 ▲"), "숏": ("#fcf2f2", "#f1d4d4", "#b23b3b", "숏 ▼"), "관망": ("#f5f6f8", "#e3e6ea", "#5b6270", "관망 ―")}
top_box = tab_trade.container()
SUMM = []
badge_cols = tab_trade.columns(len(COINS))
exp_box = tab_trade.container(); detail_box = tab_trade.container()
try:
    with open(STATE / "flow_cases.json", encoding="utf-8") as _fh:
        CASES = json.load(_fh)["pool"]
except Exception:
    CASES = {}


try:
    with open(STATE / "fake_runs.json", encoding="utf-8") as _fh:
        FAKE_RUNS = json.load(_fh)
except Exception:
    FAKE_RUNS = {}
try:
    with open(STATE / "topdown_result.json", encoding="utf-8") as _fh:
        TOPDOWN = json.load(_fh)["table"]
except Exception:
    TOPDOWN = {}


@st.cache_data(ttl=900, show_spinner=False)
def funding_24h(sym: str):
    """최근 24시간 안에 정산된 펀딩 중 가장 낮은 값 (12-24, 안내용)."""
    try:
        d = requests.get("https://api.bitget.com/api/v2/mix/market/history-fund-rate", params={"symbol": sym, "productType": "usdt-futures", "pageSize": 3}, timeout=8).json()["data"]
        lo = pd.Timestamp.now(tz="UTC").timestamp() * 1000 - 24 * 3600 * 1000
        v = [float(x["fundingRate"]) for x in d if float(x["fundingTime"]) >= lo]
        return min(v) if v else None
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def funding_rate(sym: str):
    """지금 8시간 펀딩비 (비트겟, 막히면 OKX). +면 롱이 숏에게 냄."""
    import requests
    try:
        d = requests.get("https://api.bitget.com/api/v2/mix/market/current-fund-rate", params={"symbol": sym, "productType": "usdt-futures"}, timeout=10).json()["data"][0]
        return float(d["fundingRate"])
    except Exception:
        try:
            return float(requests.get("https://www.okx.com/api/v5/public/funding-rate", params={"instId": sym.replace("USDT", "-USDT-SWAP")}, timeout=10).json()["data"][0]["fundingRate"])
        except Exception:
            return None


def chip(t, tone=0):
    col = {1: ("#1f7a45", "#e3f2e8"), -1: ("#b23b3b", "#f8e3e3"), 0: ("#4b5563", "#eef0f3")}[int(np.sign(tone))]
    return f'<span style="display:inline-block;margin:3px 4px 0 0;padding:1px 8px;border-radius:10px;background:{col[1]};color:{col[0]};font-size:0.78rem;white-space:nowrap">{t}</span>'


def badge(nm, price, word, strength, qty_line, action, sub, preview, lines, chips="", entry=""):
    bg, bd, ac, label = BADGE[word]
    ln = "".join(f'<div style="margin-top:2px">{x}</div>' for x in lines)
    return (f'<div style="border-radius:12px;padding:12px 14px 10px 14px;margin-bottom:12px;background:{bg};border:1px solid {bd};border-left:5px solid {ac};color:#374151;line-height:1.45">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">'
            f'<span style="font-size:1.5rem;font-weight:700;color:{ac}">{label}<span style="font-size:0.85rem;font-weight:500;color:#6b7280"> {strength}</span></span>'
            f'<span style="font-size:0.95rem;color:#1f2937;font-weight:600;white-space:nowrap">{nm} {price}</span></div>'
            f'<div style="font-size:0.95rem;font-weight:600;color:#1f2937">{qty_line}</div>'
            f'<div style="margin-top:8px;padding:8px 10px;background:#ffffffdd;border-radius:8px;border:1px solid {bd}">'
            f'<div style="font-size:0.72rem;color:#6b7280;margin-bottom:2px">지금 할 일 · {sub}</div>{action}'
            + (f'<div style="font-size:0.76rem;color:#6b7280;margin-top:3px">{entry}</div>' if entry else "") + '</div>'
            f'<div style="margin-top:8px;font-size:0.86rem;color:#1f2937">{preview}</div>'
            + (f'<div style="margin-top:3px;font-size:0.84rem;color:#1f2937">{ln}</div>' if ln else "")
            + (f'<div style="margin-top:7px">{chips}</div>' if chips else "") + '</div>')


def desc(q, nm, dq):
    return "없음" if q == 0 else f"{'롱' if q > 0 else '숏'} {abs(q):.{dq}f} {nm}"


for i_c, (sym, nm) in enumerate(COINS.items()):
    if sym not in rows:
        continue
    df, v = rows[sym]
    k = equity * mult / len(COINS)
    sv = None
    if SHAPE:
        try:
            sv = load_shape(sym)
        except Exception as e:
            st.warning(f"{nm} 일봉 모양 오류: {e} — 4시간 방식만 사용")
    sp0 = 0.5 * sv["pos"] if sv else 0.0
    fl = (__import__("flow_live").W * FLW[nm]["s"] * v.get("cap", 0.0)) if (FLOW and FLW and nm in FLW) else 0.0   # 돈의 흐름 주머니
    exs = (__import__("onchain_live").W * OCH[nm]["s"] * v.get("cap", 0.0)) if (EXCH and OCH and nm in OCH) else 0.0   # 거래소 순유출 주머니 (시험)
    sp = sp0 + fl + exs
    wt = 0.5 if sv else 1.0
    tr_ = v.get("trap") or {}
    tp = tr_.get("active", 0.0) * tr_.get("cap", 0.0) if TRAP else 0.0                 # 지금 베어트랩 몫
    tp_next = tr_.get("cap", 0.0) if (TRAP and tr_.get("active_left", 0) >= 2) else 0.0   # 다음 마감 뒤에도 남는 몫
    import mtf_live as ML
    mstate = v.get("mtf") if (MTF and not SWING) else None
    fx = (lambda p: ML.factor(float(np.sign(p)), mstate)[0]) if mstate else (lambda p: 1.0)
    import cosmos_live as CL
    ers = v.get("er") if WP else None
    wf = CL.factor(ers)                                                   # 지금 봉 기준 직진 1 / 횡보 ½
    wfx = (lambda r: CL.factor(ers, CL.mid(r))) if ers else (lambda r: 1.0)
    import wave_live as WL
    wvf = (lambda p: WL.factor(v.get("wave"), float(np.sign(p)))) if WAVE else (lambda p: 1.0)
    wvr = (lambda r: WL.factor(v.get("wave"), float(np.sign(r["pos"])), CL.mid(r))) if WAVE else (lambda r: 1.0)   # 그 가격에 마감하면 (꼭짓점 되돌아 넘으면 해제)
    import trade_live as TL
    KNAME = getattr(TL, "NAME", {"익절": "전부 익절", "손절": "전부 손절"})   # 예전 trade_live.py여도 동작
    trl = v.get("trail") if TRAIL else None
    tfx = (lambda raw, price=None: TL.factor(trl, float(np.sign(raw)), price)) if trl else (lambda raw, price=None: 1.0)
    _raw = k * (wt * v["pos"] * fx(v["pos"]) * wf * wvf(v["pos"]) + sp + tp)
    vs = VAL.get(nm) if VALUE else None                                  # 가치 구간 보정 (깊은 바닥: 숏 줄임 + 작은 롱)
    bsl = k * BOTS[nm]["sleeve"] if (BOT and BOTS.get(nm)) else 0.0       # 바닥 확인 롱 몫 (시험)
    notional0 = VLv.adjust(_raw * tfx(_raw), k, vs) + bsl
    notional = sfloor(notional0, k, sym)                                  # 약한 신호도 거르지 않고 수익 극대화 크기(보통의 ¼)까지
    px = live_px(sym); last = px[0] if px else v["close"]
    stp = STEP[sym]; dq = max(0, -int(np.floor(np.log10(stp))))
    q_now = qty(notional, last, stp); has = q_now != 0
    side = ("숏" if q_now < 0 else "롱") if has else ""
    close_t = (pd.Timestamp(v["time"]) + pd.Timedelta(hours=4)).tz_convert("Asia/Seoul")
    next_t = close_t + pd.Timedelta(hours=4)
    pf = 2 if sym == "ETHUSDT" else 1
    entry = ""
    if has and px:
        ent = px[2] if q_now < 0 else px[1]
        entry = (f"{'매도1호가' if q_now < 0 else '매수1호가'} {ent:,.{pf}f} 지정가" if MAKER else "시장가") + f" · {LEV_SET}배 {MARGIN} · 증거금 약 {abs(q_now)*last/LEV_SET:,.0f} USDT"
        if abs(notional) > 1.01 * abs(notional0):
            entry += f" · 신호 약함 → 수익 극대화 크기(보통의 ¼)로 올림 ({abs(notional0):,.0f}→{abs(notional):,.0f} USDT)"
    tab_info.markdown(f"**△ {nm} 참고**")
    # 다음 마감 기준 가장 가까운 '할 일이 생기는' 가격 (위·아래)
    T = CL.split_rows(v["trig"], ers) if ers else v["trig"]
    if WAVE: T = WL.split_rows(T, v.get("wave"))
    if trl: T = TL.split_rows(T, trl)
    raw_of = lambda r: k * (wt * r["pos"] * fx(r["pos"]) * wfx(r) * wvr(r) + sp + tp_next)
    tgt_of = lambda r: sfloor(VLv.adjust(raw_of(r) * tfx(raw_of(r), CL.mid(r)), k, vs) + bsl, k, sym)
    up = dn = None
    # 기준 포지션: 내 입력 또는 '직전 마감 목표를 그대로 따랐다'
    _rawp = k * (wt * v["pos_prev"] * fx(v["pos_prev"]) * CL.factor(v.get("er_prev") if WP else None) * (WL.factor(v.get("wave_prev"), float(np.sign(v["pos_prev"]))) if WAVE else 1.0) + sp + tp)
    q_prev = qty(sfloor(VLv.adjust(_rawp * (TL.factor(v.get("trail_prev"), float(np.sign(_rawp))) if TRAIL else 1.0), k, vs) + bsl, k, sym), last, stp)
    def app_entry(q):
        for st_ in (v.get("trail"), v.get("trail_prev")):
            if st_ and st_.get("dir") and np.sign(q) == st_["dir"]: return st_["c0"], st_["t0"]
        return None, None
    mine = MY.get(sym) if MY else None
    if mine is not None:
        ref_q, ref_e = (float(round(mine[0] / stp) * stp) if mine[0] else 0.0), mine[1]; ref_src = "내 입력"   # 실제 보유 그대로 (상한으로 자르지 않음)
    else:
        ref_q = q_prev; ref_e, _t0 = app_entry(q_prev); ref_src = "앱 기준"
    _hb = held if mine is not None else (lambda a_, b_: b_)                 # 허용 폭은 내 포지션 모드에서만 (앱 기준 모드는 쌓이지 않게)
    q_do = _hb(ref_q, q_now)                                              # 실제로 들고 있을 수량 (작은 차이는 그대로)
    kind, ktxt = TL.classify(ref_q, q_do, last, ref_e, stp, nm)
    if q_do == ref_q and abs(q_now - ref_q) > stp / 2:
        ktxt += f" <span style='font-size:0.8rem;color:#6b7280'>· 앱 목표 {abs(q_now):.{dq}f}와 차이 {abs(q_now - ref_q) / abs(ref_q):.0%} → 30% 미만은 그대로</span>"
    if mine is not None and ref_q and not ref_e and kind in ("익절", "부분익절"):          # 평단이 없으면 익절인지 손절인지 모름
        kind = {"익절": "정리", "부분익절": "부분정리"}[kind]; ktxt += " · 평단을 넣으면 익절/손절로 표시"
    elif mine is not None and ref_q and not ref_e and kind == "뒤집기":
        ktxt = ktxt.replace(" 익절", " 정리").replace(" 손절", " 정리")
    _fail = []                                                             # 12-13: 켜 둔 부품의 자료를 못 받으면 조용히 빠져 목표가 틀어짐 → 보류
    _vf_ = set(v.get("fail", []))                                         # load() 안에서 실패한 부품 (자료 없음과 '해당 없음'을 구분)
    if FLOW and ("돈의 흐름" in _vf_ or not (FLW and nm in FLW)): _fail.append("돈의 흐름")
    if TRAIL and "추적 익절" in _vf_: _fail.append("추적 익절")
    if MTF and not SWING and "흐름 정렬" in _vf_: _fail.append("흐름 정렬")
    if WAVE and "파동" in _vf_: _fail.append("파동")
    if _fail:
        q_do = ref_q; kind = "보류"; has = q_do != 0; side = ("숏" if q_do < 0 else "롱") if has else ""
        ktxt = f"{'·'.join(_fail)} 자료를 못 받음 → 목표가 틀릴 수 있어 <b>지금 포지션 그대로</b> · 몇 분 뒤 새로고침 (계속되면 △ 근거·검증의 접속 진단)"
    if st.session_state.get("_nf"):                                        # 저장값 확인 전 → 주문 지시 보류
        q_do = ref_q; kind = "보류"; has = q_do != 0; side = ("숏" if q_do < 0 else "롱") if has else ""
        ktxt = "저장된 자본·포지션을 아직 확인 안 함 → 맨 위 안내대로 비트겟과 맞춘 뒤 버튼을 누르면 지시가 나옵니다"
    if px and MAKER and abs(q_do - ref_q) > 1e-12:         # 주문 방향 = 바뀌는 쪽 (숏 줄이기 = 사기 → 매수1호가)
        _buy = q_do - ref_q > 0
        entry = f"{'매수1호가' if _buy else '매도1호가'} {(px[1] if _buy else px[2]):,.{pf}f} 지정가 {'사기' if _buy else '팔기'}" + (f" · {LEV_SET}배 {MARGIN} · 증거금 약 {abs(q_do)*last/LEV_SET:,.0f} USDT" if has else "")
    if kind in ("부분익절", "익절") and trl and TL.factor(v.get("trail_prev"), float(np.sign(_rawp))) == 1.0 and TL.factor(trl, float(np.sign(_raw))) < 1.0:
        ktxt += " · 최고점 대비 2ATR 되돌림"
    # 진입 뒤 평단 (다음 마감 판정용)
    if mine is not None and mine[1] and np.sign(mine[0]) == np.sign(q_now): e_now, e_src = mine[1], "내 평단"
    elif mine is not None: e_now, e_src = last, "지금 가격"                 # 내 포지션 기준: 새로 들어가면 지금 가격이 평단
    else:
        e_now, _t0 = app_entry(q_now); e_src = "앱 기준 평단"
        if e_now is None: e_now, e_src = last, "지금 가격"
    lines = []
    for r in T:
        tg = _hb(q_do, qty(tgt_of(r), last, stp))
        if abs(tg - q_do) < stp / 2: continue
        if r["lo"] >= v["close"] - 1e-9 and (up is None or r["lo"] < up[0]): up = (r["lo"], tg, r)
        if r["hi"] <= v["close"] + 1e-9 and (dn is None or r["hi"] > dn[0]): dn = (r["hi"], tg, r)
    tf_now = tfx(_raw)
    for edge, arrow, word_ in ((up, "▲", "위"), (dn, "▼", "아래")):
        if edge and np.isfinite(edge[0]):
            kd, tx = TL.classify(q_do, edge[1], edge[0], e_now, stp, nm)
            if kd in ("부분익절", "익절") and trl and np.sign(raw_of(edge[2])) == trl.get("dir") and tfx(raw_of(edge[2]), CL.mid(edge[2])) < tf_now:
                tx += " · 최고점 대비 2ATR 되돌림" + (" (½이 최소 주문 단위보다 작아 전량)" if (edge[1] == 0 and abs(tgt_of(edge[2])) > 0.5) else "")
            lines.append(f"{arrow} <b>{edge[0]:,.{pf}f}</b> {word_}로 마감 → " + TL.pill(kd, tx))
    # 상단 한눈 배지
    word = "관망" if not has else side
    vd = RL.verdict(v["dir"]); strength = ""
    if has:
        strength = "(강)" if "(강)" in vd else "(약)"
        if not vd.startswith(side): strength = "(약해짐)"
    change = np.sign(q_prev) != np.sign(q_now)
    action = TL.pill(kind, ktxt, big=True)
    sub = f"{close_t:%H:%M} 마감 · " + ("내 포지션 기준" if mine is not None else f"직전 목표 {desc(q_prev, nm, dq)} 기준")
    hold = ""
    if has and e_now and e_src != "지금 가격":
        _pn = np.sign(q_now) * (last / e_now - 1)
        _t0s = f", {pd.Timestamp(app_entry(q_now)[1]).tz_convert('Asia/Seoul'):%m-%d %H:%M}" if (e_src == "앱 기준 평단" and app_entry(q_now)[1]) else ""
        hold = f"{e_src} {e_now:,.{pf}f}{_t0s} · 지금 <b style='color:{'#15803d' if _pn >= 0 else '#b91c1c'}'>{_pn:+.1%}</b> {'수익 중' if _pn >= 0 else '손실 중'}"
        if trl and np.sign(q_now) == trl.get("dir"):
            if TRAIL and trl.get("cut"): hold += " · 절반 익절 완료(이 방향 끝날 때까지 ½)"
            elif trl.get("cut_px") is not None: hold += f" · 부분익절 감시 중 (최고 {trl['peak']:,.{pf}f})"
            else: hold += f" · {trl['arm_px']:,.{pf}f} {'위' if trl['dir'] > 0 else '아래'}까지 가면 부분익절 감시 시작"
    qline = (f"{abs(q_do):.{dq}f} {nm} · 약 {abs(q_do)*last:,.0f} USDT" if has else "포지션 없음")
    if has and e_now and e_src != "지금 가격":
        _pn = np.sign(q_now) * (last / e_now - 1)
        qline += f" · 평단 {e_now:,.{pf}f} <b style='color:{'#15803d' if _pn >= 0 else '#b91c1c'}'>{_pn:+.1%}</b>"
        if trl and np.sign(q_now) == trl.get("dir") and TRAIL and trl.get("cut"): qline += " · ½ 익절 완료"
    # 지금 가격이면 다음 마감에 (마감 확인 뒤 실행 — research/intrabar.py: 봉 중간 즉시 실행은 손해)
    _rw = next((r for r in T if (not np.isfinite(r["lo"]) or r["lo"] <= last) and (not np.isfinite(r["hi"]) or last < r["hi"])), None)
    if _rw is not None:
        _kp, _tp = TL.classify(q_do, _hb(q_do, qty(tgt_of(_rw), last, stp)), last, e_now, stp, nm)
        preview = (f"지금 가격({last:,.{pf}f})이면 {next_t:%H:%M} 마감에도 <b>그대로</b>" if _kp in ("유지", "관망")
                   else f"지금 가격({last:,.{pf}f})으로 {next_t:%H:%M}에 마감하면 → " + TL.pill(_kp, _tp) + "<span style='font-size:0.76rem;color:#6b7280'>마감 확인 뒤 실행</span>")
    else:
        preview = ""
    if kind == "보류":                                                     # 자료 실패 중엔 다음 마감 예고도 같은 틀린 목표로 계산됨 → 숨김
        preview = ""; lines = []
    arw = lambda x: "▲" if x > 0 else ("▼" if x < 0 else "―")
    _vd = RL.verdict(v["dir"]); _st = "강" if "(강)" in _vd else ("약" if "(약)" in _vd else "중립")
    chips = chip(f"추세 {arw(v['dir']) if _st != '중립' else '―'} {_st}", v["dir"] if _st != "중립" else 0); more = ""
    mood = ""
    if v.get("fake_streak") is not None:
        mx = FAKE_RUNS.get(sym, {}).get("max_run")
        if v.get("open_ret") is not None and has:
            mood = f"이번 방향 {'+' if v['open_ret'] >= 0 else ''}{v['open_ret']:.1%} · "
        mood += f"가짜 전환 연속 {v['fake_streak']}번" + (f" (최장 {mx})" if mx else "")
        if change: mood += " · 새 방향 4번 중 3번은 가짜"
    if v.get("mtf"):
        f_, ag_ = ML.factor(float(np.sign(v["pos"])), v["mtf"])
        tag = {2: "크기 ½", 1: "크기 그대로", 0: "크기 1.5배"}.get(ag_, "")
        chips += chip(f"주{arw(v['mtf']['dW'])} 일{arw(v['mtf']['dD'])} 4H{arw(v['pos'])}" + (f" · {tag}" if (tag and MTF) else ""), 0)
        wsg = float(np.sign(v["mtf"]["dW"]))
        if wsg != 0:
            import topdown as TD
            code = int(wsg > 0) * 4 + int(np.sign(v["mtf"]["dD"]) == wsg) * 2 + int(np.sign(v["dir"]) == wsg)
            tdi = TOPDOWN.get(str(code))
            if tdi:
                mood = f"{TD.label(code).replace(' · ', '·')} · 4주 내 전환 {tdi['flip']:.0%}<br>" + mood
    wv = v.get("wave")
    _WDN = {0.25: "¼", 0.5: "½"}.get(float(WL.DN), f"{WL.DN:g}배")
    if wv and "label" in wv:
        _a = lambda x: "▲" if x > 0 else ("▼" if x < 0 else "―")
        _lab = (wv["label"].replace("완성", "끝").replace(" (0-3)", "").replace(" (0-4 유효)", "").replace("·", " ")
                .replace(" (높은 저점)", "(높은 저점)" if wv["dir"] > 0 else "(낮은 고점)"))
        _txt = f"파동 소{_a(wv['dirs'][2.0])} 중{_a(wv['dirs'][4.0])} 대{_a(wv['dirs'][8.0])} · 중파동 {_lab}"
        if wv.get("active"):
            _txt += f" → {'롱' if wv['dir'] > 0 else '숏'} {WL.UP:g}배 · 반대 {_WDN} · {wv['stop']:,.0f} {'아래' if wv['dir'] > 0 else '위'}면 해제" if WAVE else " (설정에서 켜야 반영)"
        mood += ("<br>" if mood else "") + _txt
        _wc = chip(f"파동 {_lab}" + (f" → {'롱' if wv['dir'] > 0 else '숏'} {WL.UP:g}배" if (wv.get("active") and WAVE) else ""), wv["dir"] if wv.get("active") else 0)
        if wv.get("active") and WAVE: chips += _wc
        else: more += _wc
    case = ""
    if OCH and nm in OCH:
        _oz = OCH[nm]["z"]
        _exc = chip(f"거래소 30일 {'순유출' if OCH[nm]['pct30'] < 0 else '순입금'} {_oz:+.1f}σ" + (f" → {'롱' if exs > 0 else '숏'} 쪽 +{abs(k * exs):,.0f}" if (EXCH and abs(k * exs) >= 0.5) else ""), _oz if abs(_oz) >= 0.5 else 0)
        if EXCH: chips += _exc
        else: more += _exc
    if BOTS.get(nm):
        _bx = BOTS[nm]
        _bc = chip(BLv.label(_bx, 0) +(f" → 롱 +{bsl:,.0f}" if bsl >= 0.5 else ""), 1 if _bx["active"] else 0)
        if BOT and _bx["active"]: chips += _bc
        else: more += _bc
    if VAL.get(nm):
        _vs = VAL[nm]
        _vc = chip((f"가치 {VLv.label(_vs)}" + (f" → 롱 +{k * _vs['vl']:,.0f}" if k * _vs["vl"] >= 0.5 else "")) if VALUE
                   else f"MVRV {_vs['mvrv']:.2f} · 실현가 {_vs['rp']:,.0f}" + (" (깊은 바닥)" if _vs["mvrv"] < 0.8 else " (실현가 아래)" if _vs["mvrv"] < 1 else ""), 1 if (VALUE and _vs["kv"] < 1) else 0)
        if VALUE and _vs["kv"] < 1: chips += _vc
        else: more += _vc
    if FLW and nm in FLW:
        import flow_live as FLv
        _sc = FLW[nm]["score"]
        _nd = FLW[nm].get("neg_days", 0)
        if _nd >= 3: more += chip(f"코인베이스 프리미엄 음수 {_nd:.0f}일째 (미국 수요 약함)", -1)
        elif FLW[nm].get("pos_days", 0) >= 3: more += chip(f"코인베이스 프리미엄 양수 {FLW[nm]['pos_days']:.0f}일째 (미국 수요 강함)", 1)
        chips += chip(f"돈의 흐름 {FLv.label(_sc)} {_sc:+.1f}σ" + (f" → {'롱' if fl > 0 else '숏'} 쪽 +{abs(k * fl):,.0f}" if (FLOW and abs(k * fl) >= 0.5) else ""), _sc if abs(_sc) >= 0.5 else 0)
        if has and CASES:
            _ag = float(np.sign(q_now)) * _sc
            _key = "흐름 강하게 같은 쪽 (≥1σ)" if _ag >= 1 else ("흐름 약하게 같은 쪽" if _ag > 0 else ("흐름 약하게 반대" if _ag > -1 else "흐름 강하게 반대 (≤−1σ)"))
            _c = CASES.get(_key)
            if _c:
                _tier, _col = ("높음", "#15803d") if _ag >= 1 else (("낮음", "#b91c1c") if _ag <= -1 else ("보통", "#4b5563"))
                case = (f"<span style='display:inline-block;border:1px solid {_col}55;color:{_col};border-radius:10px;padding:1px 8px;font-size:0.8rem;font-weight:700'>신뢰도 {_tier}</span>"
                        f"<span style='font-size:0.78rem;color:#4b5563'> 과거 같은 경우({side} + {_key.split(' (')[0]}) 7일 뒤 이 포지션 맞음 {_c['hit']:.0%} · 평균 {_c['mean']:+.1%}</span>")
    _fr = funding_rate(sym)
    if _fr is not None and has:
        _pay = np.sign(q_now) * _fr > 0; _day = abs(_fr) * 3 * abs(q_do) * last
        _fc = chip(f"펀딩 {_fr * 100:+.4f}%/8h · {side} {'냄' if _pay else '받음'} 하루 약 {_day:.2f} USDT" + (" · 과열" if abs(_fr) >= 0.0005 else ""), (-1 if _pay else 1) if (abs(_fr) >= 0.0005 or _day >= 0.01) else 0)
        if abs(_fr) >= 0.0005: chips += _fc
        else: more += _fc
    _sv = None
    if v.get("struct"):
        try:
            import structure_live as STR
            _sv = STR.view(v["struct"], int(np.sign(q_now))); more += chip("구조 · " + _sv["chip"], 0)
        except Exception:
            _sv = None
    if DOM:
        import dominance_live as DL
        mood += "<br>" if mood else ""
        if sym == "BTCUSDT":
            mood += (f"USDT.D {DOM['usdt_d']:.2f}% · 7일 {DL.label(DOM['u_z7'])}({DOM['u_z7']:+.1f}σ) · 1년 범위 {DOM['u_lvl']:.0%} · BTC.D {DOM['btc_d']:.1f}% {DL.arrow(DOM['btc_d_tr'])}"
                     if "u_z7" in DOM else f"USDT.D {DOM['usdt_d']:.2f}% {DL.arrow(DOM['usdt_d_tr'])} · BTC.D {DOM['btc_d']:.1f}% {DL.arrow(DOM['btc_d_tr'])}")
        else:
            mood += (f"TOTAL3 7일 {DL.label(DOM['t3_z7'])}({DOM['t3_z7']:+.1f}σ) · 30일 {DL.label(DOM['t3_z30'])}({DOM['t3_z30']:+.1f}σ) · 알트 비중 {DL.arrow(DOM['alt_tr'])}"
                     if "t3_z7" in DOM else f"TOTAL3 {DL.arrow(DOM['t3_tr'])} · 알트 비중 {DL.arrow(DOM['alt_tr'])}")
    _pn_now = (np.sign(q_now) * (last / e_now - 1)) if (has and e_now and e_src != "지금 가격") else None
    SUMM.append({"nm": nm, "side": side, "has": has, "pnl": _pn_now, "kind": kind, "txt": ktxt, "next": next_t, "line": lines[0] if lines else ""})
    if kind in ("익절", "부분익절"):
        _tk = f"toast_{sym}_{close_t:%m%d%H}"
        if not st.session_state.get(_tk):
            st.session_state[_tk] = True
            st.toast(f"{nm} {KNAME.get(kind, kind)} — {ktxt}. 규칙대로 수익을 챙길 차례입니다.")
    with badge_cols[i_c]:
        st.markdown(badge(nm, f"${last:,.{pf}f}", word, strength, qline, action, sub, preview, lines, chips, entry if (kind not in ("유지", "관망", "보류")) or (kind != "보류" and not has and abs(notional) > 0.5) else ""), unsafe_allow_html=True)
        if mine is not None and abs(q_do - ref_q) > stp / 2:             # 카드대로 주문했으면 한 번 눌러 내 포지션 갱신
            _buy = q_do - ref_q > 0
            _fill = (px[1] if _buy else px[2]) if (px and MAKER) else last
            if q_do == 0:
                _np = {"dir": "없음", "q": 0.0, "e": 0.0}
            elif ref_q != 0 and np.sign(ref_q) == np.sign(q_do) and not ref_e:      # 평단 모르는 채 같은 방향 조정 → 평단은 계속 모름
                _np = {"dir": "롱" if q_do > 0 else "숏", "q": abs(q_do), "e": 0.0}
            elif ref_q == 0 or np.sign(ref_q) != np.sign(q_do):
                _np = {"dir": "롱" if q_do > 0 else "숏", "q": abs(q_do), "e": round(float(_fill), 2)}
            elif abs(q_do) > abs(ref_q):                                  # 추가 → 가중 평균
                _np = {"dir": "롱" if q_do > 0 else "숏", "q": abs(q_do), "e": round(float((abs(ref_q) * ref_e + (abs(q_do) - abs(ref_q)) * _fill) / abs(q_do)), 2)}
            else:                                                         # 줄이기 → 평단 그대로
                _np = {"dir": "롱" if q_do > 0 else "숏", "q": abs(q_do), "e": float(ref_e)}
            _lbl = "포지션 없음" if _np["dir"] == "없음" else f"{_np['dir']} {_np['q']:.{dq}f} @{_np['e']:,.{pf}f}"
            if st.button(f"{nm} 카드대로 체결함 → 내 포지션 {_lbl}로 저장", key=f"fill_{sym}", help="다 체결된 뒤 누르기. 체결가는 지금 호가로 계산 — 일부만 체결됐거나 평단이 다르면 위 '내 실전 포지션'에서 고치면 됩니다"):
                st.session_state["_pos_pending"] = {sym: _np}; st.session_state["_fill_px"] = {sym: float(_fill)}
                st.rerun()
    if mood:
        tab_info.markdown(f'<div style="font-size:0.85rem;color:#4b5563;line-height:1.5">{mood}</div>', unsafe_allow_html=True)
    tb = []; seg = []
    for r in reversed(T):                                   # 위 가격대 → 아래, 같은 결과가 이어지면 한 줄로
        tgt = _hb(q_do, qty(tgt_of(r), last, stp))
        _px = r["lo"] if np.isfinite(r["lo"]) and r["lo"] >= v["close"] else (r["hi"] if np.isfinite(r["hi"]) else last)
        _kd, _tx = TL.classify(q_do, tgt, _px, e_now, stp, nm); act = f"{_kd} · {_tx}"
        if seg and seg[-1][2] == tgt and seg[-1][3] == act: seg[-1][0] = r["lo"]
        else: seg.append([r["lo"], r["hi"], tgt, act])
    for lo_, hi_, tgt, act in seg:
        lo = "" if not np.isfinite(lo_) else f"{lo_:,.1f}"; hi = "" if not np.isfinite(hi_) else f"{hi_:,.1f}"
        rng = "어느 가격이든" if not (lo or hi) else (f"{lo} 위" if not hi else (f"{hi} 아래" if not lo else f"{lo} ~ {hi}")); here = lo_ <= last < hi_
        tb.append({"다음 4H 마감가": rng + ("  ← 지금" if here else ""), "그때 포지션": (f"{'숏' if tgt < 0 else '롱'} {abs(tgt):.{dq}f} {nm} (약 {abs(tgt)*last:,.0f} USDT)" if tgt else "없음"),
                   "할 일": act})
    _det = detail_box.expander(f"△ {nm} 자세히 — 가격표 · 근거 · 차트", expanded=False)
    if more or case: _det.markdown((case + "<br>" if case else "") + more, unsafe_allow_html=True)
    _det.caption(f"{next_t:%H:%M} 마감가에 따라")
    if kind == "보류": _det.caption("보류 중 — 가격표는 자료가 돌아오거나 저장값을 확인한 뒤에 다시 계산됩니다")
    else: _det.dataframe(pd.DataFrame(tb), hide_index=True, width="stretch")
    if _sv:
        _det.caption("구조 지도 · " + _sv["text"] + " — 방향은 앱, 구조는 '어디서 뚫리기 쉬운지'만 (크기엔 안 씀)")
        _det.dataframe(pd.DataFrame([{**r, "가격": f"{r['가격']:,.{pf}f}"} for r in reversed(_sv["rows"])]), hide_index=True, width="stretch")
    _hzt = _hz_table()
    if _hzt and q_do != 0 and kind != "보류":
        try:
            _ad = abs(float(v["dir"])); _bk = "약함" if _ad < 0.34 else ("보통" if _ad < 0.67 else "강함"); _sg_ = "롱" if q_do > 0 else "숏"
            _det.caption(f"△ 기간별 전망 — 지금 {_sg_} · 점수 {v['dir']:+.2f} ({_bk}). 과거 11년, 앱이 이 강도로 한 방향이었던 4시간 마감 뒤 그 기간이 지났을 때 가격이 그 방향이었던 비율")
            _det.dataframe(pd.DataFrame([{"": f"이 강도({_bk})", **{k_: f"{_hzt['적중'][k_][_bk]:.1%}" for k_ in _hzt["기간"]}},
                                         {"": "전체", **{k_: f"{_hzt['전체적중'][k_]:.1%}" for k_ in _hzt["기간"]}}]), hide_index=True, width="stretch")
            _det.caption("몇 시간~하루는 50~53%로 동전 던지기에 가까움 → 마감 직후 몇 시간 손익으로 맞고 틀림을 판단하지 않기. "
                         "우위는 며칠~몇 달에 걸쳐 쌓이고(신호가 강할수록 큼), 수익은 적중률보다 '맞을 때 크게'에서 나옴. "
                         "1달·3달은 겹치지 않는 표본이 약 250·80개라 참고만 · 주문엔 안 씀.")
        except Exception:
            pass
    sr = []
    if np.isfinite(v["res"]): sr.append(f"저항 {v['res']:,.1f}")
    if np.isfinite(v["sup"]): sr.append(f"지지 {v['sup']:,.1f}")
    tab_info.caption(f"{RL.verdict(v['dir'])} · 점수 {v['dir']:+.2f} (추세 {v['tsmom']:+.2f} / 호흡 {v['breath']:+.2f}) · " + " · ".join(sr)
               + f" · {close_t:%m-%d %H:%M} 마감 기준" + (" · 지정가 (30분 안 되면 새 호가로 다시 지정가 → 그래도 안 되면 다음 마감에 따라잡기, 시장가는 쓰지 않기)" if MAKER else ""))
    if v.get("er"):
        e_ = v["er"]
        tab_info.caption(f"결 · {e_['mode']} (효율비 {e_['er']:.2f}) — " + ("수익이 나는 구간" if e_["mode"] == "직진" else "본전 구간, 그대로 따르기"))
    if v.get("regime"):
        tab_info.caption(f"상황 · {v['regime']} — 방법은 고정, 크기만 변동성에 맞춤")
    if v.get("f53"):
        tab_info.caption("5파·3파 판별 · " + " │ ".join(f53_txt(f, sym) for f in v["f53"]) + " — 참고 (크기엔 안 씀)")
    if tr_:
        if tr_.get("active", 0) > 0:
            ttxt = f"발생 ({pd.Timestamp(tr_['last_event']).tz_convert('Asia/Seoul'):%m-%d %H:%M} 마감) → 롱 유지 남은 {tr_['active_left']}봉"
        elif tr_.get("armed_level"):
            ttxt = f"대기 — {tr_['armed_level']:,.1f} 위로 {tr_['armed_left']}봉 안에 마감하면 롱" + (f" (+{k*tr_['cap']:,.0f} USDT)" if TRAP else "")
        else:
            ttxt = f"없음 · 감시 저점 {tr_['last_low']:,.1f}" if tr_.get("last_low") else "없음"
        tab_info.caption(f"베어트랩 · {ttxt}" + ("" if TRAP else " (설정에서 켜야 반영)"))
    if sv:
        side_s = "롱" if sv["side"] > 0 else "숏"; held_s = "롱" if sv["held_side"] > 0 else ("숏" if sv["held_side"] < 0 else "없음")
        mte = f"{sv['m_te']:+.1%}" if sv["m_te"] is not None else "-"
        tab_info.caption(f"두 달 모양: 지금 모양은 '{side_s} 모양' (모양 {sv['cluster']}번 · 학습기간 다음 10일 평균 {sv['m_tr']:+.1%}, 확인기간 {mte}) · "
                   f"모양 몫은 {sv['since']}부터 {held_s} 유지 중 (남은 {sv['days_left']}일, 10일 단위로만 바꿈) · 모양 몫 {k*sp0:+,.0f} + 4시간 몫 {k*wt*v['pos']:+,.0f} = 합계 {notional:+,.0f} USDT (+롱 / −숏)")
        with tab_info.expander(f"△ {nm} 두 달 모양 보기", expanded=False):
            fg = go.Figure()
            fg.add_trace(go.Scatter(y=sv["shape"], mode="lines", name="지금 60일 모양", line=dict(color="#1f4fbf", width=3)))
            fg.add_trace(go.Scatter(y=sv["centroid"], mode="lines", name=f"모양 {sv['cluster']}번 대표 모양", line=dict(color="#9a9a9a", width=2, dash="dot")))
            fg.update_layout(height=240, margin=dict(l=5, r=5, t=10, b=5), xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False), legend=dict(orientation="h"))
            st.plotly_chart(fg, width="stretch", key=f"shp_{sym}")
    _det.plotly_chart(chart(df, v), width="stretch", key=f"ch_{sym}")

try:
    with open(STATE / ("certainty_flow.json" if (MTF and WAVE and FLOW) else ("certainty_wave.json" if (MTF and WAVE) else ("certainty_mtf.json" if MTF else "certainty.json"))), encoding="utf-8") as _fh:
        _cert = json.load(_fh)
    _tb = _cert["table"].get(f"{'maker' if MAKER else 'taker'}|{float(mult)}")
    if _tb:
        _y, _y3 = _tb["1년"], _tb["3년"]
        exp_box.caption(f"배율 {mult} · 1년 뒤 수익일 확률 {_y['p']:.0%} · 중앙 {_y['med']:+.0%} · 나쁜 10% {_y['p10']:+.0%} · 한 달은 동전 던지기 → 신호를 건너뛰지 말 것")
        with tab_info.expander(f"△ 확실성 — 지금 설정(배율 {mult}, {'지정가' if MAKER else '시장가'})으로 하면", expanded=False):
            _rows = [{"기간": k, "수익 날 확률": f"{v['p']:.0%}", "중앙값": f"{v['med']:+.0%}", "나쁜 10%": f"{v['p10']:+.0%}", "좋은 10%": f"{v['p90']:+.0%}",
                      "중간에 −30% 낙폭 겪을 확률": f"{v['dd30']:.0%}"} for k, v in _tb.items()]
            st.dataframe(pd.DataFrame(_rows), hide_index=True, width="stretch")
            _a = _cert.get(f"asym|{'메이커' if MAKER else '테이커'}", {})
            if _a:
                st.caption(f"{'비트겟 ' + _cert['period'] + ' (돈의 흐름 자료가 있는 기간, 좋았던 시기라 낙관적일 수 있음)' if 'period' in _cert else '5년'} BTC·ETH 실제 손익을 30일 단위로 섞어 4천 번 다시 뽑은 결과(펀딩비 반영){' · 파동 2배/¼ 반영해 12-14에 다시 계산' if 'wave' in _cert else ''}. 한 달은 동전 던지기에 가깝고 시간이 갈수록 확실해짐. "
                           f"방향 적중률은 약 50%지만 맞을 때 더 크게 먹어서 수익이 남 (이긴 달 {_a['mon_win']:.0%}, 평균 {_a['mon_avg_w']:+.1%} / 진 달 평균 {_a['mon_avg_l']:+.1%}). "
                           "한두 달 성적으로 방법을 바꾸지 마세요.")
except Exception:
    pass

with tab_info.expander("△ 코인 비중(÷2)·신호 비율 재검토 — 대안 23개 (12-14)", expanded=False):
    st.markdown("""
**지금 계산**: 코인당 포지션 = 자본 × 배율 ÷ 2 × 방향 점수(추세 7~90일 부호 평균 50% + 호흡 50%) × min(연 40% ÷ 그 코인 변동성, 3) × 흐름 정렬·파동·추적 익절 + 돈의 흐름 몫.
- **÷2는 '돈 반반'이 아니라 '위험 반반'**: 각 코인을 자기 변동성으로 나누므로 덜 흔들리는 BTC(11년 평균 연 59%)가 ETH(80%)보다 USDT로 약 1.4배 크게 잡힘. 실제 전략 흔들림 BTC 16~21% · ETH 17~18%(배율 1), 두 전략 상관 0.43 → 0.52.
- **지금 크기가 작은 이유**: 12-07 기준 연 변동성 BTC 112% · ETH 115% (평소의 1.5~2배) → 크기 한도 0.35 (평소 0.6~0.85). 거친 장에서 작게 가는 건 설계대로.

**시험** (같은 변동성으로 맞춘 연 로그성장 차 · 앞 ~2021 / 뒤 2022~ · 2016~2026, 엔진은 배포 앱과 같음)

| 바꾼 것 | 앱 대비 | 앞 / 뒤 | 판정 |
|---|---|---|---|
| BTC 비중 40~45% | +0.5~0.7%p | 이득이 앞에서만 | 잡음 (t 0.4~0.6) |
| BTC 비중 55~70% | −0.8~−5.0%p | 둘 다 − | 나쁨 (ETH 샤프가 조금 높음) |
| 전략 수익 역변동성 비중 | −0.3~+0.7%p | +3 / −3 | 잡음 |
| 상관 보정 CF (Baltas·Kosowski) | −2.3~−3.2%p | 0 / −5~−7 | 나쁨 (상관 높은 최근에 손해) |
| 전체 2단 변동성 맞춤 | +0.4%p | +7 / −7 | 시기에 따라 갈림 |
| 범위 변동성 (파킨슨·가먼클라스·로저스새철, 불량 봉 정리) | +3.0~+4.0%p | 둘 다 + | **잡음** — 종가 변동성에 1.08만 곱해도 +3.4%p |
| 변동성 더 느리게 / 빠르게 | +1.2%p | −5 / +8, +9 / −7 | 시기에 따라 정반대 |
| 크기 상한 2배 / 4배 | 0 | 0 | 차이 없음 |
| t값 비례 방향 점수 (위험조정 모멘텀) | −4.5~−7.9%p | 0 / −10~−18 | 나쁨 |
| 추세 60 : 호흡 40 / 40 : 60 | +0.8 / −5.6%p | −4 / +7, − | 갈림 / 나쁨 |

- **23개 전체 다중 검정(SPA)**: '하나라도 앱보다 낫다' p = 0.87 → 없음. 크기 수준만 조금 바꿔도 ±3%p가 생기는 잡음 바닥이 있어, 그보다 작은 차이는 의미 없음.
- 11-17 조율(숫자 20종 74가지 · 조합 500개)에서도 지금 값이 꼭대기 근처였음 → **지금 설정 유지**.
- 자료 주의: 코인베이스 2017년 불량 체결 봉(BTC 04-15, ETH 06-21)이 고가·저가 기반 계산을 왜곡 → 정리 뒤 다시 시험함.
""")

def _stage(months, ret, lev):
    """실전 누적 수익률 → 추정 우위(과거 성적의 몇 %인가)와 권장 최대 배율. 2022-08~ 카드 1배의 하루 평균·표준편차 기준, 시작 가정 평균 58%."""
    d = months * 30.4; mu, sd = 0.00147, 0.01336; H_ = np.array([0, .25, .5, .75, 1.]); w = np.array([.10, .15, .30, .25, .20])
    s1 = (np.log1p(max(ret, -0.99)) + 0.5 * (lev * sd) ** 2 * d) / lev                       # 1배로 환산한 단순손익 합
    z = np.log(w) - (s1 - H_ * mu * d) ** 2 / (2 * sd ** 2 * d); z = np.exp(z - z.max()); h = float((z * H_).sum() / z.sum())
    k = 1 if h < .25 else 2 if h < .35 else 3 if h < .45 else 4
    return h, min(k, 2 if months < 12 else 3 if months < 24 else 4)


with tab_info.expander("△ ETH 다시 보기 — 부진 원인과 새 방향 분석 (12-29)", expanded=False):
    st.markdown("""
**진단**: 최근 180일 ETH 손익 +3.4%(배율 1)는 2022년 뒤 같은 길이 구간 중 **하위 1%**. 같은 기간 BTC는 +30.9%로 정상.

| 무엇이 문제인가 (ETH만, 최근 180일) | 결과 |
|---|---|
| **흐름 정렬 역가중** | 끄면 +2.0% → +17.6% → **부진의 주원인**. 단 2024·2025년엔 크게 도움 |
| 변동성 예측 크기 | 실제/예측 0.99로 정확. 크기를 바꿔도 손익 차이는 우연 범위 |
| 잦은 뒤집기 (24시간 유지 · 두 번 확인) | −0.2 · +0.3%p → 원인 아님 |
| 시세 받기 버그 (12-29 고침) | 200봉마다 한 봉이 빠지고 있었음. 방향은 거의 같고 크기가 크게 틀린 마감이 2~3% → ETH 부진의 원인은 아님 |
| 우연인가 | 앞으로 우위가 과거의 절반이면 이런 반년은 셋에 한 번꼴 |

**ETH 새 방향 분석 — BTC 신호 절반 섞기** (ETH는 BTC를 따라가는 힘이 커서, 자기 차트만 보면 가짜 흐름에 흔들림)

| 시험 | 지금 앱 | BTC 섞기 |
|---|---|---|
| ETH 11년 샤프 (흐름 제외) | 1.92 | 2.01 |
| 같은 위험 연 차이: 2017~21 / 2022~ | — | **−4.6** / **+8.4%p** |
| 2022~26 해마다 | — | +2 · +10 · +5 · +11 · +14%p |
| 실제 카드 (두 코인, 2022-08~) | 샤프 2.02 | 2.12 (+7.5%p, −6~+22) |
| 2025년~ ETH만 | 1.60 | **1.98** |
| 맞춘 적 없는 알트 상위 50 / 20 | 0.98 / 0.98 | 1.16 / 1.13 |
| 위약: 알트에 ETH 신호 섞기 | 0.98 / 0.98 | 0.94 / 0.91 (효과 없음) |
| 신호를 하루 늦게 | — | +5.4%p |

- **앱을 모르는 설계자**에게 2024년까지 자료로 ETH 전략을 새로 만들게 했더니 스스로 'ETH 추세와 BTC 추세 반반'을 골랐음. 그 전략 자체는 봉인 2025~ 샤프 0.72로 앱보다 약함 → 통째로 바꿀 이유는 없음.
- **아직 켜지 않는 이유**: 2021년까지는 손해라 '앞·뒤 모두 +' 기준 미달, 24개 후보 다중 검정 p 0.90. → **2027-03-01 채택 후보**로 두고 매일 비교.
- 탈락: 롱·숏 다른 속도(−8.3 · −3.9%p), 빠르게·느리게(−5.6 · −6.1), 알트 지수 섞기(−0.3), BTC와 어긋나면 ½(+0.3), 백지안 섞기(카드 −11), 변동성 5가지(−4.0~+1.0).

**24시간 예상 폭**: 1·7·30일 변동을 함께 보는 방식(HAR)으로 새로 표시. 2022-08까지 자료로 맞춰 그 뒤로 확인 — 실제 이동이 표시 폭 안에 든 비율 69% (최근 60일 70%). 방향이 아니라 흔들림 크기.
""")
    ethx_box = st.empty()

with tab_info.expander("△ 목표 도달 분석 — 기준·흐름·평단가·수량을 의심해 보기 (12-27)", expanded=False):
    st.markdown("""
네 에이전트가 의심을 하나씩 맡아 시험 (후보와 판정법은 결과 전에 고정 · 새로 시험한 안 약 140개).

| 의심 | 시험 | 결과 |
|---|---|---|
| 기준이 너무 빡빡한가 | 채택 정책 9가지를 2019년부터 해마다 적용 | **절반은 맞음**: 진짜 +5%p 규칙을 놓칠 확률 29%. 그러나 풀어 주면 가짜 채택이 6 → 15~49%로 늘고, 실제 성적은 나아지지 않음 |
| 과거 차트에 얽매였나 | 스스로 적응하는 방식 20가지 | 모두 탈락. 작년 가장 좋던 설정과 올해 성적의 상관 0.01 → 최근에 맞춰 바꿀수록 손해 |
| 평단가 관리 | 되돌림 지정가·분할·돌파 뒤 진입·불타기·본전 손절 등 22가지 | 합격 0. 첫 진입가는 중립. 되돌림을 기다리다 못 타면 연 −37~−61%p |
| 롱숏 수량 | BTC·ETH 비율, 롱숏 비대칭, 확신 비례 등 25가지 | 합격 0. 반반·대칭이 적정 |

**흐름을 못 읽는 것처럼 보이는 이유**: 진입 열 번 중 일곱 번은 지고, **상위 10% 구간(평균 24.5일 보유)이 11년 손익의 138%** 를 범. 나머지 90%는 합쳐서 손실. 횡보에서 흔들리며 잃는 것이 큰 흐름 하나를 잡는 값. 미리 횡보를 가려내는 방법은 못 찾음(지난 30일 효율로는 구별 안 됨).

**목표(2032·2034년 말 50억) 도달 확률** — 앞으로의 우위를 모른다고 보고 계산 (평균 58% 가정 / 비관 35% 가정 · 청산·세금 일부 제외)

| 2,000 USDT + 월 75, 8년 | 도달 | 원금 미만 | −70% 넘는 낙폭을 겪음 |
|---|---|---|---|
| 고정 2배 | 12% / 4% | 13% / 28% | 25% / 47% |
| 고정 3배 | 27% / 11% | 16% / 33% | 51% / 73% |
| 고정 4배 | 32% / 14% | 20% / 38% | 73% / 88% |
| 낙폭 바닥 3배 (지금 앱 기본) | 18% / 6% | 18% / 35% | 0% / 0% |
| **단계: 1년째 2배 → 2년째 3배까지 → 뒤 4배까지** | **30% / 13%** | 19% / 38% | 63% / 78% |

- 처음부터 4배로 가나 증거를 보며 올리나 8년 도달은 거의 같음 → **서두를 이유가 없음**. 대신 6년이면 30% → 14%로 반토막.
- 도달을 크게 바꾸는 것: **실제 우위**(100%면 86%, 50%면 8%, 25%면 0%) > 기간·입금 > 배율.
- 도달 50%에 필요한 월 입금 (2,000 USDT 시작, 고정 3배, 6년 / 8년): 우위 100% 104 / 0 · 70% 2,060 / 415 · 50% 7,070 / 2,750 USDT.
- 한계: 4.4년 손익을 섞어 만든 미래라 없던 국면은 빠져 있음. 단계 정책은 결과를 본 뒤 만든 것.
""")
    _g = st.columns(3)
    _gm = _g[0].number_input("실전 개월 수", 1, 120, 6, key="stg_m"); _gr = _g[1].number_input("그동안 수익률 (%, 입금 제외)", -99.0, 100000.0, 0.0, step=5.0, key="stg_r"); _gl = _g[2].number_input("평균 배율", 0.5, 6.0, 2.0, step=0.5, key="stg_l")
    _gh, _gk = _stage(float(_gm), _gr / 100, float(_gl))
    st.markdown(f"**단계 배율** │ 추정 우위 {_gh:.0%} │ 권장 최대 **{_gk}배**" + (" (1년까지는 2배가 상한)" if _gm < 12 else " (2년까지는 3배가 상한)" if _gm < 24 else ""))

with tab_info.expander("△ 네 에이전트 토론 — 이 틀은 자기 확신인가 (12-27)", expanded=False):
    st.markdown("""
**방법**: 앱을 모르는 설계자 2명이 2024년까지 자료로만 새 전략을 만들고, 2025년~2026-12-23은 봉인했다가 한 번만 채점. 검사 1명은 앱을 공격, 1명은 행동·파산 위험을 분석. 합격 기준은 채점 전에 고정 (ede2d115…).

| 전략 (같은 채점기) | ~2024 샤프 | 봉인 2025~ 샤프 |
|---|---|---|
| 지금 앱 (흐름 제외 · 봉인 기간을 이미 본 적 있어 유리) | 2.03 | 1.76 |
| **백지안** (1~8주 범위 안 위치, 숏 ½) | 1.36 | **1.04** |
| 즉각 반응안 (48시간+480시간 추세, 매시간) | 1.56 | 0.34 |
| 그냥 보유 (변동성 맞춤) | 1.05 | −0.67 |

- **추세를 따르는 우위는 진짜**: 앱을 모르는 사람이 만들어도 봉인 기간에 통했음.
- **앱이 남보다 뛰어난 정도는 불확실**: 덧붙인 규칙의 이득은 전부 2022년 이후에 몰림. 맞춘 적 없는 알트 상위 20에서는 백지안(1.10)이 앱(0.98)과 비슷. 앞으로 샤프는 **1.0~1.4**로 보는 게 타당.
- **즉각 반응은 졌음**: 1~8시간 늦어도 성적이 거의 같고, 급변 직후 1시간 추격은 기간마다 부호가 뒤집힘. 4시간 마감이면 충분.
- 새 규칙 시험: '백지안과 방향이 어긋나면 ½' → 11년 +0.8%p, 알트 0 ~ +0.6%p, 실제 카드 **−4.0%p** → 탈락.

**배율** (3년, 배율을 줄이지 않을 때: 중앙값 · −50% 낙폭 확률)

| 배율 | 우위 그대로 | 우위 절반 | 우위 없음 |
|---|---|---|---|
| 1 | 4.5배 · 0% | 2.0배 · 1% | 0.90배 · 32% |
| **2** | 15.9배 · 1% | 3.3배 · 33% | 0.69배 · 90% |
| 3 | 35.4배 · 16% | 4.2배 · 76% | 0.49배 · 99% |
| 4 | 56.0배 · 52% | 4.2배 · 96% | 0.31배 · 100% |

→ 우위가 절반이면 3배에서 4배로 올려도 더 벌지 못하고 위험만 커짐. 네 명 중 배율을 물은 두 명 모두 **2배** 추천.

**지금 고정하는 경보**: 역가중의 기여(켬−끔)가 고점에서 −20%p에 닿으면 1.25 / 1 / 0.75로 약하게 바꾸는 안을 정기 검토에 올림 (12-23 현재 −16.4%p).

**한 달에 한 번 스스로 묻기**: ① 자정 뒤에 매매·앱 작업을 한 날이 며칠인가 ② 정해진 6번 말고 시세를 본 횟수 ③ 규칙에 없는 주문은 몇 건, 손실 직후였나 ④ 계획에 없던 입금·빚·숨긴 손실이 있나 ⑤ 규칙을 바꾼 것 중 미리 정한 기준을 통과한 비율
""")

with tab_info.expander("△ 코인끼리 펀딩 — 자동 모의 기록과 판정 (12-27 시작, 돈 없이)", expanded=False):
    try:
        import whale_live as WHc
        _cj = st.cache_data(ttl=3600, show_spinner=False)(WHc.load)("carry_verdict.json")
        _c_old = (pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timestamp(_cj["last"])).days
        st.markdown(f"**{_cj['status']}** · 끝난 주 {_cj['weeks']} · 마지막 {_cj['last']}" + (f" · 다음 판정 {_cj['next_look']}주째" if _cj.get("next_look") else " · 정해진 판정을 모두 마침"))
        if _c_old >= 3: st.warning(f"펀딩 기록이 {_c_old}일째 멈춰 있습니다 — GitHub 저장소의 Actions 탭을 확인하세요.")
        for _k, _v in _cj.get("looks", {}).items(): st.markdown(f"- {_k}주 판정: 누적 {_v['sum']:+.1%} · 샤프 {_v['sharpe']:.2f} · 앞 {_v['first']:+.1%} / 뒤 {_v['second']:+.1%}")
        st.caption("이번 주 롱: " + ", ".join(_cj["long"])); st.caption("이번 주 숏: " + ", ".join(_cj["short"]) + " — 관찰용, **매매에 안 씀**")
    except FileNotFoundError:
        st.caption("아직 기록이 없습니다. GitHub 저장소의 Actions 탭에서 '고래 기록과 판정'을 한 번 실행하세요. 비공개 저장소라면 whale-data 가지의 CARRY.md에서 볼 수 있습니다.")
    except Exception as e_:
        st.caption(f"펀딩 기록을 읽지 못했습니다 ({type(e_).__name__}) — 매매에는 영향 없음.")
    st.markdown("""
**규칙 (고정)**: 월요일 한국 9시 무렵, 비트겟 거래대금 상위 50개 코인을 3·7·14·30일 펀딩 순위 평균으로 줄 세워 낮은 16개 롱, 높은 16개 숏(합 1배). 비중이 목표의 1.5배로 불어나면 줄임. 방향을 맞히지 않고 '과열된 쪽이 내는 이자'와 되돌림을 받음.

**폐지 코인까지 넣은 재시험** (바이낸스 936개 중 주식·금속 236개 제외, 2020-08~2026-11, 비용 0.1%, 실제 펀딩)

| 항목 | 결과 |
|---|---|
| 연 수익 · 샤프 · 낙폭 | +23% · 1.37 · −21% |
| 세 구간 샤프 (20~22 / 23~25 / 최근 1년) | 1.68 / 1.09 / 1.33 |
| 해마다 | +15 · +70 · **−10** · +15 · +24 · +9 · +22% |
| 요일·개수·비용 등 19가지 변형 | 모두 + (샤프 0.84~1.56) |
| 따로 짠 코드로 재현 (교차 검토) | 샤프 1.39, 낙폭 −21% |
| 무작위로 뽑기 200번 | 평균 −0.54, 최고 0.43 |
| 후보 13가지 다중 검정 | p 0.008 |
| 앱 카드와 상관 | +0.04 |

**앱에 1배 더하면** (2022-08~): 샤프 2.04 → 2.17, 연 +234% → +278%, 낙폭 −34% → −36%. 같은 위험이면 연 +9%p지만 90% 구간 −4~+23이라 **아직 확실하지 않음.**

**언제 도움이 되나**: 앱은 횡보(시간의 52%)에서 샤프 0.76으로 가장 약하고, 펀딩은 그때 1.20으로 가장 강함. 앱이 잃은 15달 중 11달에서 펀딩은 +. 단 앱 낙폭이 20%를 넘은 기간에는 펀딩도 손실이었음 → 보험은 아님.

**약점**: '1.5배 넘으면 줄이기'는 시험 도중 더한 규칙(빼면 샤프 1.31, 낙폭 −25%) · 주식·금속을 못 거르면 최근 1년 샤프 0.24 → 비트겟의 실물자산 표시로 거름.

**위험**: 숏 코인 폭등(MYX는 나흘 만에 12배, 2025-09) · 16개씩 줄여 8개씩이면 최근 1년 샤프 ≈ 0 → **적은 개수로 흉내 내면 안 됨** · 최근 180일 ≈ 0 · 비트겟과 바이낸스가 뽑는 코인은 약 60%만 겹침.

**판정**: 26 · 52 · 78주. 누적 −12% 아래면 탈락, 52주부터 샤프 0.7 이상에 앞·뒤 모두 +면 합격. 진짜면 76%, 우연이어도 24%가 합격하므로 이것만으로 증명은 안 되고, 과거 시험과 함께 봄. 합격해도 자동 매매는 없음.
""")

with tab_info.expander("△ 본체 대결 — 맞춘 적 없는 코인 493개에서 전문가 방식 5가지와 겨루기 (12-27)", expanded=False):
    st.markdown("""
**왜**: BTC·ETH에서만 비교하면 BTC·ETH에 맞춘 지금 방식이 유리함. 그래서 설정을 고를 때 한 번도 쓰지 않은 코인(폐지 포함, 그때 거래대금 상위 50 · 20)을 중립 시험장으로 씀. 후보와 기준은 결과 전에 고정 (cc4838de…).

| 방식 (샤프) | 중립 상위 50 | 중립 상위 20 | BTC·ETH 11년 | 실제 카드 |
|---|---|---|---|---|
| **지금 앱** | **0.98** | **0.98** | **2.05** | **2.02** |
| 비선형 추세 (Moskowitz 등 2025) | 0.59 | 0.71 | 1.55 | 1.03 |
| 되돌림형 추세 (Baz 등 2015) | 0.66 | 0.78 | 1.69 | 1.16 |
| 이동평균 교차 묶음 | 0.08 | 0.05 | 0.91 | 0.42 |
| 돈치안 돌파 묶음 (Zarattini 등 2025) | 0.60 | 0.64 | 1.59 | 0.90 |
| 회귀 기울기 | 0.46 | 0.55 | 1.24 | 0.75 |
| 앱 ½ + 6가지 평균 ½ | 0.89 | 0.96 | 2.11 | 1.73 |

- **지금 앱은 중립 시험장에서 7년 모두 +.** 끼워 맞춘 방식이면 여기서 무너졌어야 함. 다만 샤프는 BTC·ETH의 절반 → 앞으로의 기대도 과거의 절반쯤으로 잡는 근거.
- **조심할 점**: 5가지를 모두 이겼지만 이동평균 교차 말고는 차이가 우연 범위. 2021까지는 비선형·되돌림형이 더 나았음(1.18 vs 0.68). 허용 폭을 0.05로 줄이면 앱 0.75, 2위 0.64로 격차가 좁아짐.
- **역가중도 중립 시험장에서 확인**: 뼈대만 2022~ 0.80 → 역가중 1.04 (상위 50). 2021까지는 도움 없음(1.17 → 1.00) — BTC·ETH와 같은 모습.

**더 발전시키려 시험한 것**

| 시도 | 결과 | 판정 |
|---|---|---|
| 알트 16.8만 표본에서만 배운 AI로 크기 조절 | 카드 −6~−8%p | 탈락 |
| 같은 AI를 본체로 | 샤프 0 안팎 | 탈락 |
| 알트 추세 폭으로 조절 (같은 쪽 / 반대) | −7.0 / +1.9%p (우연 범위) | 탈락 |
| 전체 코인 펀딩 쏠림이면 ½ | +1.9%p (−11~+14) | 탈락 |
| 알트 상위 20 추세 묶음 더하기 | 같은 위험 −1.8%p | 탈락 |
| 설정 14가지 (추세 비중·빠르기·변동성·역가중 강약) | 세 시험장 모두 이긴 것 0 | 지금 유지 |
| **코인끼리 펀딩 더하기** | 같은 위험 +9%p (−4~+23) | **관찰** |

**배운 점**: 카드 성적만 보면 '모두 정렬되면 아예 쉬기'가 +21%p로 가장 좋아 보이지만, 2021까지 −23%p이고 중립 시험장에선 효과가 없음 → 함정. 방향 맞히기는 넓은 고원 위라 더 짜낼 것이 적고, 발전은 **서로 다르게 움직이는 수익원을 더하는 쪽**에 있음.
""")

with tab_info.expander("△ 설정 점검 — 체크 항목 12가지 켜고 끄기 + 펀딩 차익 (12-27)", expanded=False):
    st.markdown("""
기본값에서 하나씩만 바꿔 비교. 기준은 결과 보기 전에 적어 둠 (c99cd5aa…). 값은 같은 위험에서 연 성장 차 (괄호 = 90% 구간).

| 바꾼 것 | 실제 카드 2022-08~ | 11년 엔진 | 판정 |
|---|---|---|---|
| 역가중 끄기 | **−29.5%p** (−43~−15) | +0.2%p | 켜 두기 |
| 역가중 거꾸로 (큰 흐름과 같으면 키우기) | **−53.8%p** (−75~−33) | −1.6%p | 하지 않기 |
| 파동 끄기 | −6.8%p (−22~+8) | **−4.0%p** (−7~−1) | 켜 두기 |
| 추적익절 끄기 | −10.7%p (−26~+5) | +0.5%p | 켜 두기 |
| 돈의 흐름 끄기 | −0.4%p (−22~+19) | 자료 없음 | 그대로 |
| 롱 전용 장기 방식 | −124.6%p | −17.5%p | 쓰지 않기 |
| 두 달 모양 반반 | −24.1%p | −6.9%p | 끄기 |
| 베어트랩 · 바닥 확인 롱 | +6.8 · −2.5%p (우연 범위) | +0.8 · +1.3%p | 끄기 |
| **가치 구간 보정** | **+7.1%p** (+4~+10) | +1.3%p (−0.4~+2.9), 9/11년 | **다음 채택 1순위** |
| **거래소 순유출** | +5.2%p (−3~+14) | **+2.4%p** (+0.6~+4.3), 10/11년 | 자료 문제로 보류 |

- **가치 보정**: 배율 3 연 +230% → +246%, 낙폭 같음. 하루 늦어도 +4.4%p, 사흘 늦으면 +1.2%p. 긴 하락장(2018·2019)에선 손해.
- **거래소 순유출**: 12월 들어 BTC가 하루 8만~20만 개 빠진 것으로 잡힘(거래소 내부 이동으로 보임) → 신호가 평소의 5배, 켜면 BTC가 숏에서 롱으로 뒤집힘. 과거 값도 나중에 고쳐졌을 수 있어 성적을 그대로 믿기 어려움.
- 12가지 다중 검정: 실제 카드 p 0.001 (가치 보정) · 11년 p 0.10 (순유출).

**왜 큰 흐름과 같을 때 줄이나**: 주봉·일봉·4시간이 모두 같아진 때는 이미 많이 간 뒤라 되돌림이 잦음. 방향은 그대로 들고 가고 크기만 줄임. 4시간이 먼저 돌아선 자리가 새 큰 흐름의 시작이라 거기서 키움. (다만 2021년까지는 효과가 없었음)

**펀딩 차익 (방향을 안 맞히는 수익원)**

| 방식 | 연 수익 | 샤프 | 지금 앱과 상관 | 판정 |
|---|---|---|---|---|
| 현물 사고 선물 숏 | +2.4% (2025·26년 ≈ 0) | 4.5 | −0.03 | 수익이 너무 작음 |
| 코인끼리: 펀딩 낮은 코인 롱 · 높은 코인 숏 (28개 안팎, 주 1회) | +20% | 1.30 | +0.02 | **유망 · 관찰** |

코인끼리는 앱에 1배 더하면 샤프 2.03 → 2.28. 기간·요일·개수를 바꿔도 모두 +(0.55~1.44), 무작위 60번은 평균 −0.5·최고 0.35. 최근 180일은 거의 0. → 폐지 코인까지 넣어 다시 시험했고 자동 모의 기록을 시작함 (위 '코인끼리 펀딩').
""")

with tab_info.expander("△ 분석법 증명 — 연역 · 반증 · 대칭 · 귀납 · 귀류 · 베이즈 (12-24)", expanded=False):
    st.markdown("""
흐름 주머니를 뺀 엔진, 11년 BTC·ETH 기준 (샤프 2.25 · ~2021 2.62 · 2022~ 1.89).

| 증명 방식 | 물음 | 결과 | 판정 |
|---|---|---|---|
| 연역 | 추세 매매는 언제 버나 | 이득 = 자기공분산의 합. 30~90일 분산비 BTC 1.19~1.41 · ETH 1.13~1.19 (1보다 크면 추세가 이어짐), p 0.04~0.17 · 14일 이하는 ≈ 1 | 약하게 성립 |
| 반증 | 방향을 무작위로 바꾼 시장에서도 버나 | 가짜 시장 300번 평균 −0.20, 최고 +0.65 | **통과** |
| 대칭 | 상승장 덕인가 | 거울 시장(오름↔내림) 2.22 · 상승분 제거 2.01 · 숏만도 + | **통과** |
| 귀납 | 맞춘 적 없는 코인에서도 버나 | 67개 중 81% + · 묶음 0.95 (같은 기간 BTC·ETH 1.84) | **통과, 단 절반** |
| 귀류 | 부품이 꼭 필요한가 | 추세만 2.03 · 호흡만 1.65 → 둘 다 필요. 파동은 BTC·ETH +4.5%p지만 다른 코인에선 도움 없음 (켬 0.95 · 끔 1.00) | **파동 의심** |
| 베이즈 | 수백 번 고른 것을 감안하면 | 우연일 확률은 낮음 (500번 시험 가정에도 진짜 98%) · 2022년 이후만으로 회의적으로 보면 믿을 샤프 0.5~1.3 | 진짜지만 부풀려짐 |

**따라 나오는 것**
1. **앞으로의 우위는 과거의 절반쯤으로 보는 게 맞음** — 다른 코인 결과(52%)와 베이즈 값이 같은 곳을 가리킴.
2. **이득은 드문 날에 몰림** — 11년 중 가장 좋은 76일(2%)을 빼면 연 +40%가 +5%로 줄어듦. 며칠 쉬거나 일찍 파는 것이 가장 비싼 실수.
3. **우위가 절반이면** (1년, 자동 낙폭 규칙 없이 배율 고정)

| 배율 | 중앙 수익 | 손실로 끝날 확률 | 보통 낙폭 |
|---|---|---|---|
| 2 | +42% | 22% | 31% |
| 3 | +65% | 24% | 45% |
| 4 | +68% | 28% | 54% |
| 5 | +56% | 34% | 62% |

   → 4는 3보다 수익이 거의 안 늘고 낙폭만 커짐. 3이 상한에 가까움.
4. **알트의 이득은 BTC·ETH와 같은 이득** — BTC·ETH 몫을 빼면 알트 고유 샤프 −0.03. 같은 방식을 알트로 넓혀도 새 수익이 아님.
5. **짧은 실적으로는 알 수 없음** — 실제 샤프가 1이면 실력인지 확인하는 데 약 2.7년. 60일 검증판은 '카드를 잘 따랐나'만 알려 줌.

**검토 등록 (2027-03-01)**: 파동 2/¼ → 약하게(1.5/½) 또는 끄기. 새 자료에서도 다른 코인과 BTC·ETH 모두 도움이 안 되면 약화. 지금은 BTC·ETH에서 9/11년 이겨 유지.

**한계**: 반증·대칭 시험은 규칙을 고른 자료와 같은 11년을 씀 · 다른 코인도 같은 시기라 완전히 독립된 증거는 아님 · 다른 코인은 지금 거래량 상위라 살아남은 코인에 치우침.
""")

with tab_info.expander("△ 하이퍼리퀴드 고래 — 자동 기록과 자동 판정 (12-24 시작)", expanded=False):
    try:
        import whale_live as WHv
        _wj = st.cache_data(ttl=3600, show_spinner=False)(WHv.load)()
        _old_d = (pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timestamp(_wj["last"])).days
        st.markdown(f"**기록 {_wj['days']}일째** · 마지막 {_wj['last']}" + (f" · 다음 판정까지 약 {_wj['left']}일" if _wj.get("left") else " · 정해진 판정을 모두 마침"))
        if _old_d >= 3: st.warning(f"고래 기록이 {_old_d}일째 멈춰 있습니다 — GitHub 저장소의 Actions 탭을 확인하세요.")
        st.dataframe(pd.DataFrame([{"신호": n_, "상태": _wj["signals"][h_]["status"], "판정 기록": " · ".join(f"{k_}개 {t_['diff']:+.1%}/년 (p {t_['p']:.3f})" for k_, t_ in _wj["signals"][h_]["looks"].items()) or "-"} for h_, n_ in _wj["names"].items()] + [{"신호": k_, "상태": "탈락", "판정 기록": "과거 복원: " + v_} for k_, v_ in _wj.get("past", {}).items()]), hide_index=True, width="stretch")
        for _c in ("BTC", "ETH"):
            _w = _wj["now"][_c]
            if _w.get("long") is not None: st.markdown(f"- {_c} 고래 롱 {_w['long'] / 1e6:,.0f}백만 · 숏 {_w['short'] / 1e6:,.0f}백만 달러 (지갑 {_w['wallets']:.0f}개) — 참고용, **매매에 안 씀**")
    except FileNotFoundError:
        st.caption("아직 기록이 없거나 저장소가 비공개라 앱에서 읽지 못합니다. GitHub 저장소의 Actions 탭에서 '고래 기록과 판정'을 한 번 실행하세요. 비공개 저장소라면 결과는 whale-data 가지의 README에서 볼 수 있습니다.")
    except Exception as e_:
        st.caption(f"고래 기록을 읽지 못했습니다 ({type(e_).__name__}) — 매매에는 영향 없음.")
    st.markdown("""
**하는 일**: 매일 한국 9시 23분쯤 GitHub가 하이퍼리퀴드 큰 지갑(자산 상위 1,000 + 이번 달 손익 상위 300)의 BTC·ETH 포지션·청산가를 저장하고, 같은 자리에서 판정까지 함.

**과거 복원으로 먼저 판정 (12-24)**: 14개월을 기다리지 않으려고, 지갑별 체결 기록으로 지난 포지션을 되살림. 누적 거래 3억 달러 이상 지갑 중 무작위 1,000개(망한 지갑도 포함 → 살아남은 고래만 보는 착시 없음), 초단타 빼고 하루 고래 25명 안팎, 2025-06~2026-12.

| 신호 (앱에 작게 얹기) | 같은 위험 연 성장 차 | 앞 / 뒤 | 판정 |
|---|---|---|---|
| 고래 전체 따라가기 | −2.8%p (536일) | −2.5 / −3.1 | 탈락 |
| 잘 버는 고래 따라가기 | −9.4%p (113일, 표본 적음) | −6.2 / −12.7 | 탈락 |
| 잃는 고래 반대로 | −7.5%p (430일) | −7.7 / −7.4 | 탈락 |
| 고래 전체 반대로 (결과를 본 뒤 추가) | +0.8%p | +0.7 / +0.8 | 관찰 |

→ **고래를 따라가면 손해.** 고래가 롱으로 쏠린 뒤 7~14일은 오히려 약했음 (순위상관 −0.09 ~ −0.20). 비트파이넥스 큰손 결과와 같은 방향이지만, 반대로 가도 이득은 우연 범위.

**새 기록으로 계속 볼 신호 2가지**: 30% 안 청산 물량이 많은 쪽으로(과거 자료가 없음) · 고래 전체 반대로. 신호 120 · 240 · 365개째 딱 3번 판정, 첫 판정은 약 5개월 뒤.
- 합격 = 같은 위험 성장이 늘고, 앞·뒤와 BTC·ETH 각각 모두 +, p < 0.0167. 차가 0 이하면 바로 탈락.
- 가짜 자료 시험: 정보 없는 신호 합격 약 6%, 뚜렷한 신호(상관 0.2) 56%, 강한 신호(0.3) 89% 검출. 빨라진 대신 14개월 방식(1%)보다 잘못 합격할 가능성이 커짐.
- 중간 성적은 일부러 안 보여 줌. 합격해도 앱 규칙은 자동으로 바뀌지 않음.
""")

with tab_info.expander("△ 새 자료 찾기 — 비트파이넥스 큰손 잔고 · CME 기관 포지션 (12-24)", expanded=False):
    try:
        import bfx_live as BFv
        _bf = st.cache_data(ttl=3600, show_spinner=False)(BFv.state)
        for _c in ("BTC", "ETH"):
            _b = _bf(_c, str(STATE / "bfx_ref.json"))
            st.markdown(f"- 지금 **{_c}** 큰손 롱 잔고 {_b['size']:,.0f}{_c} · 30일 {_b['chg']:+.0%} · 평소 대비 {_b['z']:+.1f}σ → 관찰 신호 {'숏 쪽' if _b['sig'] < 0 else '롱 쪽'} {abs(_b['sig']):.2f} (0~1, **매매에 안 씀**)")
    except Exception:
        st.caption("비트파이넥스 자료를 받지 못했습니다 (관찰용이라 매매에는 영향 없음).")
    st.markdown("""
**왜**: 가격·차트로 만든 규칙은 거의 다 시험해서, 한 번도 안 쓴 자료를 찾음. 조건은 과거 기록이 길고, 무료이고, 공개 시각을 알 수 있는 것. 규칙과 방향은 결과 보기 전에 적어 둠 (사전 등록 75985d13…).

| 자료 | 규칙 (앱 위에 작은 주머니 0.25) | 같은 위험 연 성장 차 (~2021 / 2022~) | 이긴 해 |
|---|---|---|---|
| **비트파이넥스 마진 롱 잔고** (큰손 실제 포지션, 2016~) | **30일 늘면 숏 쪽 · 줄면 롱 쪽** | **+4.3%p (+5.1 / +3.7)** | 7/10 |
| | 7일 변화 반대 | +1.2%p (−5.0 / +6.8) | 6/10 |
| | 잔고 수준 반대 | −2.1%p (−7.1 / +2.4) | 5/10 |
| | 숏 잔고 30일 변화 반대 | +1.1%p (+8.6 / −5.6) | 5/10 |
| | 앱 방향과 맞으면 키우고 어긋나면 줄이기 | +1.3%p (+2.8 / −0.1) | 7/10 |
| CME 선물 (미국 정부 공시, 2018~) | 헤지펀드 반대 · 자산운용사 따라가기 · 소액 반대 | −6.1 · −4.1 · −6.4%p | 3 · 3 · 2/8 |

다중 검정(SPA) p = 0.34 → **채택 없음**. 큰손 롱 잔고만 **그림자 후보**.

**큰손 롱 잔고가 의미 있어 보이는 이유**: 이 큰손들은 떨어질 때 계속 사 모으고 오를 때 팜. 그래서 잔고가 빠르게 늘 때는 하락이 아직 안 끝났을 때가 많았음.
- 변화 기간 14·21·30일 +4.3~+4.9%p, 45일 이상은 0~+2%p · 하루~사흘 늦게 써도 +4~+5%p · BTC만 +2.1 · ETH만 +2.9%p.
- 시간을 어긋낸 가짜 신호 200번 평균 −2.6%p, 실제보다 나은 것 1.5%.
- '30일 가격과 반대로' 규칙은 −7.7%p → 가격을 뒤집어 본 것이 아님.

**아직 안 쓰는 이유**: 이득의 대부분이 2019년(+25%)과 2025년(+15%) 두 해에서 나옴 · 실제 카드(2022-08~)에 얹으면 같은 위험 +2.6%p (90% 구간 −5~+11)로 우연과 구별 안 됨 · 낙폭 −35%로 맞추면 연 +225% → +229%로 거의 같음.
→ 2027-03-01에 새 자료로 재판정. '돈의 흐름 절반 + 큰손 0.25' 조합(+4.9%p, −8~+16)도 그때 함께 봄.

**겹쳐서 뺀 자료**: 옵션 변동성·스큐(11-25), ETF 순유입·스테이블코인·공포탐욕(12-20), 김치 프리미엄, 거래소 입출금. **못 받은 자료**: 위키백과 비트코인 조회수(요청 제한).
""")

with tab_info.expander("△ 상황별 운용법 — 단타 · 스윙 · 장기 · 물타기 18가지 시험 + 최근 논문·영상 (12-24)", expanded=False):
    st.markdown("""
**기획**: 30~90일(느린) 추세와 7~14일(빠른) 추세로 장을 네 국면으로 나누고, 국면마다 어떤 방식이 돈이 되는지 11년 자료로 시험 (사전 등록 c542cca4…).

**국면별 방식 성적** (샤프, ~2021 / 2022~)

| 국면 (시간 비율) | 앱 그대로 | 장기 보유 | 단타(따라가기) | 단타(거꾸로) |
|---|---|---|---|---|
| 상승 (31%) | **+3.2 / +2.7** | +3.6 / +1.5 | +2.0 / +0.4 | −2.7 / −1.3 |
| 조정 (26%) — 큰 추세 ▲ 단기 ▼ | **+1.6 / +0.7** | +0.5 / +0.1 | +0.3 / −1.3 | −1.0 / +0.2 |
| 하락 (22%) | **+1.7 / +1.7** | +1.8 / +1.1 | +1.1 / −0.1 | −1.7 / −0.7 |
| 반등 (22%) — 큰 추세 ▼ 단기 ▲ | **+1.6 / +0.8** | −1.7 / 0.0 | −0.2 / −0.2 | −0.6 / −0.8 |

→ 2022년부터는 네 국면 모두 앱 그대로가 1등. 상승·하락이 뚜렷할 때 크게 벌고, 조정·반등에서는 적게 범.
→ 해마다 '그때까지 가장 좋던 방식'으로 갈아타면 앱보다 연 **−14 ~ −19%p**.

**손실 난 포지션에 물타기로 버티면** (앱이 손실로 방향을 바꾼 732번 · 같은 금액을 한 번 더 넣고 본전을 기다림 · 처음 넣은 금액 대비, 비용 제외)

| | 7일 | 30일 | 90일 |
|---|---|---|---|
| 본전이 온 비율 | 81% | 90% | 93% |
| 물타기 평균 | −4.3% | −6.2% | −7.3% |
| 그냥 손절만 | −3.1% | −3.1% | −3.1% |
| 도중 최악 (하위 5%) | −46% | −72% | −101% |

→ 열 번 중 아홉 번은 본전이 오지만, 못 온 한 번이 다 가져감 (30일 실패 때 평균 −59%). 큰 추세가 내 편일 때도 같음.

| 앱 위에 얹은 규칙 | 같은 위험 연 성장 차 (~2021 / 2022~) |
|---|---|
| 같은 쪽이면 1.25배 · 어긋나면 0.75배 | −0.7%p (−2.5 / +1.3) · 실제 카드 −7.7%p |
| 장기 보유 몫 추가 · 뚜렷할 때만 | −1.9%p · +0.8%p (+9.0 / −8.5) |
| 횡보에서 절반 · 횡보에서 거꾸로 단타 | −2.6%p · −8.9%p |
| 추세 뚜렷할 때 1.25배 · 따라가는 단타 | −2.6%p · −13.5%p |
| 불리할 때 1.5배(물타기) · 절반 / 유리할 때 1.25배(불타기) | +0.3 · −0.6 / −0.6%p |
| 롱 1.2배 · 숏 0.8배 | +0.9%p (+2.7 / −1.2) |
| **펀딩 극단 음수 뒤 하루 숏 ½** | **+2.6%p (+2.6 / +2.5)** · 실제 카드 +2.5%p (−2 ~ +7) |

18가지 다중 검정(SPA) p = 0.21 → **채택 없음**.

**펀딩 극단 음수** (숏이 한쪽으로 몰려 급반등에 털리기 쉬운 때): 유일하게 개별 기준을 넘고 외부 논문과 방향도 같음. 다만 자료가 2020년부터라 7년뿐이고, 수익 자체는 늘지 않으며(7년 합 −0.7%p) 흔들림만 약 3% 줄임. ETH만 보면 하루 뒤 오르지 않았음. → **그림자 후보**, 2027-03-01 재판정. 그 전엔 매매 탭에 알림만.

**찾아본 외부 자료**
- Kang·Ryu 2026 (Risk Management): 비트코인은 느린 추세(12주)가 빠른 추세보다 낫고, 속도를 바꿔 끼우는 이득은 작음 → 위 시험과 같은 결론.
- Garg 외 2023 (JFE): 느린·빠른 추세가 어긋나면 전환점 → 국면 구분에 사용. 크기 조절은 코인에선 효과 없음.
- 펀딩 논문 2026 (AIJMR): 극단 음수 뒤 24시간 평균 +0.5%, 극단 양수는 효과 없음. 비용 미반영.
- 필라델피아 연준 2026: 고래 이체 알림은 비트코인 변동성을 하루쯤 키움 — 방향 신호로 쓰기 어려움.
- AlgoLab(유튜브) 2026: 비트코인 4시간봉에서 물타기가 한 번에 넣기보다 나빴음(연 22% vs 46.5%), BTC·ETH 추세 앙상블은 앱과 같은 구조.

**교차 검토**: 미래 정보 누출 없음 · 물타기 732건 따로 계산해 모두 일치 · 펀딩 후보의 '11년 모두 이김'은 자료 없는 4년이 섞인 착시라 바로잡음 · 카드·수익판·계획표의 코인당 상한이 모든 배율에서 일치.
""")

with tab_info.expander("△ 전체 점검 — 실제 카드 규칙을 통째로 재현 · 오류와 보완 (12-23)", expanded=False):
    st.markdown("""
**왜**: 11년 연구는 '돈의 흐름 주머니'를 뺀 엔진 기준이었음. 실제 카드(흐름 + 30% 허용 폭 + 최소 크기 + 수량 반올림 + 실제 펀딩)를 통째로 돌려 봄. 비트겟 2022-08~2026-12, 배율 3, 지정가 0.02%.
이 기간은 설정을 고를 때 이미 쓴 자료라 **앞으로의 기대 수익이 아님** — 설정끼리 비교하는 용도.

**계산식**: 카드 ↔ 수익판 ↔ 전체 기록 계산이 500개 시점에서 모두 같음 (흐름 제외 부분).

| 구성 | 연 수익 | 최대 낙폭 | 샤프 |
|---|---|---|---|
| 연구 엔진 (흐름 없음 · 이상적 체결) | +179% | −30% | 1.76 |
| **실제 카드** | **+230%** | **−35%** | **1.77** |
| 실제 카드에서 흐름만 끔 | +181% | −30% | 1.82 |
| 시장가 0.06% | +188% | −40% | 1.57 |
| 1시간 · 2시간 늦게 실행 | +228% · +247% | −39% · −36% | 1.76 · 1.84 |
| 자본 월 1회 갱신 · 한 번도 안 고침 | +216% · +58% | −34% · −23% | 1.81 · 1.65 |

**① 돈의 흐름 주머니는 지금 조합에서 위험 대비 이득이 확인되지 않음**: 같은 위험 +0.4%p (90% 구간 −17~+18), 앞 2년 +5.5 · 뒤 −3.8. 낙폭 −35%로 맞추면 켬(배율 2.95) +223% = 끔(배율 3.83) +224%. 켜면 배율을 약 1.3배 올린 것과 비슷. 시간을 어긋낸 가짜 흐름 40번보다는 모두 나아 정보는 있음 → 유지하되 2027-03-01에 재판정.
**② 배율**: 과거 성적 그대로면 높을수록 크지만, 수익이 절반으로 줄면 3년 중앙 3 ×3.0 → 4 ×2.7 → 5 ×2.2, 하위 10% ×0.96 → ×0.80 → ×0.68 (낙폭 바닥 규칙 포함). 그래서 검증판 통과 뒤 안내를 5 → 4로 낮춤.
**③ 몰림 위험**: 두 코인이 같은 방향으로 커지면 순노출이 자본의 최대 5배(3배 넘는 시간 3.2%). 4시간 한 봉 최악 −23%(배율 3), −38%(배율 5). 순노출 상한 2~4배는 모두 성적이 나빠져 채택 안 함.
**④ 허용 폭**: 흐름을 켠 상태에선 10%가 30%보다 같은 위험 +3.6%p (0~+8), 끈 상태에선 줄여도 이득 없음 → 그림자 후보.
**⑤ 고친 오류**: 09시·21시 마감 직후 흐름 값이 최대 30분 옛 값일 수 있던 문제 · 수익판·검증판이 카드의 코인당 상한(자본 2.5배)을 빼고 계산해 앱 기록이 부풀려지던 문제 (2022-08~ 연 +265% → +227%). '목표 계획'·'다음 목표까지'·'확실성' 표도 같은 상한을 넣어 다시 만듦 — 2,000 USDT·월 10만원·2032년 말 50억 달성(과거 성적 그대로): 배율 3 28% → 26%, 4 53% → 44%, 5 61% → 49%. 수익이 절반이면 어떤 배율도 1% 안팎.
**⑥ 엇갈림 연구 정정**: 아래 '방향이 엇갈릴 때' 표는 흐름을 뺀 11년 엔진 기준. 실제 카드 기준으로는 ETH 끄기 +1.7%p (−5~+9), ETH를 BTC 쪽으로 −0.8%p (−13~+12)로 우연 범위. BTC 끄기는 −9.6%p로 분명히 손해.
""")

with tab_info.expander("△ 고래·세력 입장에서 — 그들이 남기는 흔적 15가지 시험 (12-23)", expanded=False):
    st.markdown("""
**기획**: 고래 입장에서 '해야 하는 일'을 먼저 정리하고, 그 흔적을 4시간 자료로 잴 수 있는 신호로 바꿔, 앱 위 배수로 결과 보기 전에 적어 두고 한 번만 시험 (사전 등록 a38aa48e…). 판정 기준은 다른 연구와 같음.

**고래의 할 일** — 큰 물량은 반대편 상대가 있어야 채워짐
1. 뻔한 고점·저점 너머의 손절·청산 물량을 쓸고 되돌림 (**스윕**)
2. 돌파 매수를 끌어들인 뒤 되밀기 (**가짜 돌파**)
3. 추세가 길게 뻗으면 따라온 사람에게 물량을 넘김 (**분산 → 추세의 끝**)
4. 항복·광란 봉(큰 폭·큰 거래량·꼬리)에서 반대 물량을 받음 (**클라이맥스**)
5. 거래가 얇을 때(주말·거래량 적을 때) 싸게 흔듦
6. 쏠린 쪽 털기 · 진짜 돈은 현물로 들어옴

**이미 시험한 것 (다시 안 함)**: 코인베이스·테더 프리미엄 = 미국 현물 돈이 실제로 들어오나 → **채택 (돈의 흐름 주머니, 11-09)** · 펀딩 쏠림 · 펀딩+미결제약정 급증 → 탈락 (12-20) · 군중 롱숏 극단 반대 → 그림자 (12-20) · 시장가 순매수·거래량 급증·체결 크기 → 정보 거의 없음 (11-09) · 수평선 반등 52% vs 무작위 49% · 대각 추세선 = 가짜 선과 같음 (12-21).

| 흔적 → 규칙 (앱 위 배수) | 같은 위험 연 성장, 앱 대비 (앞 ~2021 / 뒤 2022~) | 이긴 해 |
|---|---|---|
| ① 스윕 되찾기 뒤 6봉, 앱이 반대면 ×½ · ×0 | +0.6%p (+9.5 / **−9.3**) · −13.6%p (+6.0 / −35.4) | 4/11 · 4/11 |
| ① 84봉 스윕 · 거래량 확인 스윕 ×½ | +1.4%p (뒤 −9.9) · +0.9%p (뒤 −7.9) | 5/11 · 4/11 |
| ① 스윕과 같은 쪽이면 ×1.25 | 0.0%p | 7/11 |
| ② 가짜 돌파 뒤 6봉, 앱이 반대면 ×½ · ×0 | +2.4%p (+5.6 / −1.1) · +0.4%p | 7/11 · 5/11 |
| ③ 추세 연장 상위 10% · 20% ×½ | +0.5%p (−1.5 / +2.6) · +0.5%p | 8/11 · 6/11 |
| ③ 추세 나이 상위 10% ×½ | +0.3%p (−0.2 / +0.8) | 9/11 |
| ④ 항복·광란 뒤 42봉 · 12봉 ×½ | −4.1%p · −1.9%p | 4/11 · 4/11 |
| ⑤ 거래량 얇은 봉에서 뒤집힘 → 6봉 ×½ | 0.0%p | 7/11 |
| ⑤ **주말(한국 토 9시~월 5시 마감)에 뒤집힘 → 6봉 ×½** | **+1.0%p (+0.5 / +1.5)** | **8/11** |

15가지 전체 다중 검정(SPA) p = 0.53 → **채택 없음**. 주말 뒤집힘만 개별 기준을 모두 넘음 → 그림자 후보.

**흔적 뒤 실제로 일어난 일** (사건 연구, 두 코인 · 앞/뒤)
- **스윕 되찾기는 반전 신호가 아님**: 예상 방향 맞힘 42~60%, 42봉 뒤 수익은 평소와 비슷하거나 더 나쁨 → 대부분 추세가 그대로 감.
- **알려진 패턴은 무너짐**: 스윕·가짜 돌파 쪽으로 줄이기는 2021년까지 도움(+9.5 · +5.6%p), 2022년부터 손해(−9.3 · −1.1%p). 'SMC·유동성 사냥'으로 널리 알려진 뒤 — 모두가 아는 자리는 고래가 거꾸로 씀.
- **항복·광란 봉 뒤 바로 받아치면 손해**: 다음 봉은 같은 쪽으로 더 가는 경우가 많음 (반대 방향 맞힘 대부분 30~47% · 표본 10~69번으로 적음).
- **추세의 끝은 있음**: 앱 봉 손익이 추세 나이 1~7일 +1~3bp → 14일 넘으면 거의 0 (BTC 2022~ 14~30일 +0.2, 30~60일 0.0), 연장 13 atr 넘으면 BTC 2022~ −0.9bp.
  그러나 끝을 미리 잘라 줄여도 +0.3~0.5%p뿐 — 앱의 추적 부분익절(최고점에서 2 atr 되돌면 절반)이 이미 그 역할을 함.
- **주말 뒤집힘은 덜 믿을 만**: 뒤집힌 뒤 6봉 손익 BTC 주말 −8 · −9bp vs 평일 +27 · −1bp, ETH 주말 +7 · −1 vs 평일 +13 · +12. BTC만 보면 10/11년 이김(t 1.96), ETH는 0.
  다만 15가지 중 하나라 우연일 수 있음 → **그림자 후보, 2027-03-01 정기 검토에서 새 자료로 판정**.

- 교차 검토 (별도 검토자): 원자료를 5개 시점에서 잘라 신호 13종·앱 포지션·연장 기준을 다시 계산해도 과거 값이 하나도 안 바뀜(미래 정보 없음) · 배수·창을 다른 방식으로 다시 만들어도 같음 · 주말 뒤집힘 +1.0%p를 따로 계산해 그대로 재현. 다만 그 효과는 거의 다 BTC에서 나오고(ETH 0), BTC 이득의 ¾이 큰 5번에 몰림. 같은 규칙을 요일 하나씩 걸어 보면 월 +0.7 · 목 +0.9 · 화 −1.3 · 금 −1.5%p → **주말 +1.0은 우연 범위 안**. 그래서 그림자 후보로 '관찰만' 하고, 새 자료에서도 이어질 때만 다시 판단.

**결론 — 이 앱 규칙은 그대로.** 고래의 흔적(스윕·가짜 돌파·클라이맥스)은 '반전 예고'가 아니라 대부분 추세가 가는 길의 소음. 고래의 가장 큰 돈은 추세를 만드는 쪽(현물 매수·매도)이고, 그 돈의 흔적(코인베이스·테더 프리미엄)은 이미 앱에 들어가 있음.
앱이 할 일은 ① 고래가 만든 추세를 늦게라도 타고 ② 흔들기는 작은 크기·4시간 종가 판단으로 버티고 ③ 오래된 추세는 추적 부분익절로 지키는 것.
""")

with tab_info.expander("△ 방향이 엇갈릴 때 — BTC·ETH 중 어느 쪽이 진짜인가 · 꼬시기 판정 규칙 23가지 (12-23)", expanded=False):
    st.markdown("""
**기획**: 11년(2016-07~2026-12) 4시간봉에서 두 코인 앱 방향이 반대인 때를 모아, '꼬시기' 쪽을 골라 끄거나 BTC 방향을 따르는 규칙을 결과를 보기 전에 적어 두고 한 번만 시험 (사전 등록 a1b580d2… · 추가 0fb44ecc…). 판정 기준은 다른 연구와 같음 (같은 위험·같은 낙폭).

**엇갈림은 흔하고 짧음**: 전체 시간의 25% · 623번 · 길이 중앙 5봉(20시간) · 60%가 하루 안에 끝남 · 30일 상관은 중앙 0.84.

**엇갈릴 때 실제로 일어난 일**
- 두 코인 다 계속 벌었음 (봉당): BTC +1.6bp (같은 방향일 때 +2.0) · ETH +0.6bp (같을 때 +2.5, 2022~엔 +0.2).
- 7일 뒤 방향을 맞힌 비율: BTC 54% · ETH 50%. **ETH가 BTC 방향대로 간 비율 50%** — BTC 방향이 ETH의 다음 움직임을 알려 주지 않음.
- 엇갈림이 끝날 때 돌아선 쪽: BTC 53% · ETH 47%. 'BTC 숏·ETH 롱'이면 BTC가 ETH 쪽(롱)으로 돌아선 경우가 59%.
- 먼저 갈라선 쪽이 다시 돌아온 비율(꼬시기) 60% — 하지만 꼬시기는 작게 잃고(377번 합 −0.77), 진짜였던 40%는 큰 추세의 시작이라 크게 범(244번 합 +1.61).

| 판정 규칙 (반대일 때만 적용) | 같은 위험 연 성장, 앱 대비 (앞 ~2021 / 뒤 2022~) | 이긴 해 |
|---|---|---|
| BTC 우선 — ETH를 BTC 방향으로 뒤집기 | −10.9%p (−16.7 / −4.4) | 3/11 |
| BTC 우선 — ETH 끄기 · ETH ½ | −2.8%p (−5.6 / +0.2) · −0.9%p | 4/11 · 4/11 |
| BTC 숏·ETH 롱일 때만 ETH 끄기 | +0.1%p (+0.2 / −0.1) | 6/11 |
| ETH 우선 — BTC 끄기 · BTC ½ | −10.1%p · −4.2%p | 1/11 · 2/11 |
| 둘 다 ½ · 둘 다 끄기 | −4.8%p · −11.9%p | 3/11 · 1/11 |
| 방향 점수가 약한 쪽 끄기 | −4.8%p (−9.9 / +0.8) | 3/11 |
| 나중에 뒤집힌 쪽(꼬시기 의심) 끄기 · 뒤집힌 지 하루 안만 | −9.1%p · −4.3%p | 1/11 · 2/11 |
| ETH/BTC 비율 추세와 어긋나면 ETH 끄기 | −2.4%p | 2/11 |
| BTC 일봉 · 주봉 방향과 다른 쪽 끄기 | −4.9%p · −7.5%p | 3/11 · 1/11 |
| 같으면 ×1.25 · 반대면 ×0.75 | −3.8%p | 3/11 |

20가지 전체 다중 검정(SPA) p = 0.92 → 앱보다 나은 규칙 없음.

**추가 (위 결과를 본 뒤 정함 — 반대일 때 오히려 키우기)**: 반대면 둘 다 ×1.25 +1.3%p · ×1.5 +2.1%p · 묶음 변동성 맞춤(1~2배) +2.3%p (+3.2 / +1.3, 8/11년, t 1.56). 그러나 같은 낙폭으로 맞춘 2022~ 성장이 나빠지고(+168% → +152~164%) SPA p 0.115 → **탈락**. 묶음 변동성 맞춤만 그림자 후보로 두고 2027-03-01 정기 검토에서 새 자료로 다시 판정.

**왜 고르면 손해인가**
1. 엇갈림 중 봉마다 맞힌 비율은 두 코인 모두 약 49%로 반반이지만, 맞을 때 버는 폭이 틀릴 때 잃는 폭보다 큼 (BTC 1.24배 · ETH 1.11배) → 각 다리 평균이 + . 단 2022~ ETH 다리는 거의 0 (봉당 +0.05bp) — 그래서 2022~만 보면 ETH를 꺼도 차이가 없음(+0.2%p), 11년 전체로는 손해(−2.8%p).
   - ETH 변동성은 BTC의 약 1.3배(연 74% vs 55%)지만, 앱이 코인별 변동성으로 크기를 나눠 엇갈릴 때 ETH 명목은 BTC의 약 절반, 위험은 0.78배 (묶음 위험의 38%). 엇갈린 날 하루 손실 하위 1%도 BTC 다리 −1.9% · ETH 다리 −1.6% (배율 1). 다만 엇갈린 날 최악 5일 중 4일은 ETH 단독 급변(2016·2019·2026-03-18).
2. 반대 포지션은 서로 일부 헤지됨 — 묶음 위험이 같은 방향일 때의 보통 ¾, 두 크기가 비슷하면 약 0.4. 한쪽을 끄면 헤지가 풀려 같은 수익에 위험이 커짐.
3. 'BTC를 따른다'는 가격이 함께 움직인다는 뜻이지, BTC의 **방향 신호**가 ETH 방향을 맞힌다는 뜻이 아님 (50%).

- 교차 검토 (별도 검토자): 자료를 6개 시점에서 잘라 다시 계산해도 과거 값이 하나도 안 바뀜(미래 정보 없음) · 원자료 종가로 손익·판정을 따로 계산해 −10.9 · −2.8 · −11.9 · −10.1 · +1.3%p 모두 같게 재현 · 'ETH가 BTC 방향대로 간 비율'은 겹치지 않는 표본으로도 50% · 먼저 갈라선 쪽이 돌아온 377번은 합 −0.77로 작게 잃고, 버틴 244번은 합 +1.61로 크게 벌어 그 쪽을 끄면 손해.

**결론 — 이 앱 규칙은 그대로.** 방향이 엇갈리면 **두 카드를 각각 그대로** 따르면 됩니다. 
""")

with tab_info.expander("△ 다코인 앱(3종)과 함께 운용 — 상관 · 같은 낙폭 자본 비율 · 실전 41건 (12-22)", expanded=False):
    st.markdown("""
**기획**: 다코인 앱 엔진(v35.10)을 비트겟 상위 100개 4시간봉(2021-10~2026-12)에 다시 돌려 거래 2,222건(거시 필터 뒤)을 만들고, 보유 중 매일 평가한 계좌를 이 앱의 하루 손익과 같은 날 기준으로 맞춤. 실전 기록 41건 중 19건이 코인·시각까지 같게 재현(R도 거의 같음: LINK +8.17 / +7.76).

| 연수익 / 최대 낙폭 | 2021-10~23 | 2024~26 |
|---|---|---|
| 이 앱만 (배율 3) | +89% / −33% | +176% / −29% |
| 다코인만 (위험 1%, 모든 신호) | +81% / −17% | +180% / −24% |
| 다코인만 (위험 1%, 9·13·17·21시만) | +56% / −9% | +86% / −21% |
| **둘 다 같은 자본: 배율 2 + 위험 1% (모든 신호)** | **+169% / −25%** | **+429% / −29%** |
| **둘 다 같은 자본: 배율 2 + 위험 1% (수동 시각)** | **+141% / −20%** | **+262% / −25%** |

- **왜 좋아지나**: 두 앱이 따로 움직임 — 하루 상관 +0.39 · 월 +0.23 (수동 시각 다코인과는 월 0.00). 2022년 하락장 이 앱 −3% · 다코인 +106%, 다코인 최악의 달(2024-05, −18%)에 이 앱 +44%.
- **같은 최대 낙폭 −30%로 맞추면 (2021-10~)**: 이 앱만 +108% · 다코인만 +185% · 함께 +321% (배율 2 + 위험 1.1%). 수동 시각이면 +108% / +107% / +257%. 샤프 1.64 · 1.85 → 함께 2.10.
- **주의**
  - 같은 기간에서 고른 값이라 부풀려짐 — 2021~23에서 고른 설정을 2024~에 쓰니 낙폭 −46%로 목표를 넘음 → **최적값의 ⅔ 정도로 시작**.
  - 다코인은 지금 상위 100개 코인으로 과거를 돌린 생존 편향.
  - 한 계좌면 ETH가 두 앱에서 반대로 나올 수 있음 (다코인 2,222건 중 55건) → 비트겟 양방향 포지션 모드, 또는 다코인 ETH 신호 건너뛰기.
  - 증거금: 이 앱 배율 2 + 다코인 12자리(위험 1%·손절 4.5%면 한 자리 명목 약 22%) → 명목 합 최대 약 4.6배.
- **다코인 실전 41건 (11-21~12-22, 모두 숏)**: 종료 30건 승률 23% · −7.5R, 보유 11건 +6.3R → 합 −1.2R. 백테스트 연속 41건의 29%가 이보다 나빴고, 11연속 손실은 41건 구간의 57%에서 나옴 → **정상 범위**. 수익은 상위 5% 거래에서 나오는 구조라 한 달로 판단 어려움.
- 교차 검토: 날짜 정렬 맞음(하루 밀면 상관 0.03~0.07), 손익 합이 청산 기준 계좌와 같음, 격자 값 직접 재계산 일치, 순서 8가지 모두 함께 쓴 쪽이 약 +130%p.

**결론 — 이 앱 규칙은 그대로.** 지금까지 찾은 것 중 같은 낙폭에서 수익을 가장 크게 늘리는 방법은 새 지표가 아니라 **두 앱을 같은 자본 기준으로 함께 쓰기**. 시작 예: 두 앱 모두 '전체 자본'을 자본으로 넣고 이 앱 배율 2 · 다코인 위험 1% (최적의 약 ⅔). 적용 여부는 사용자 결정.
""")

with tab_info.expander("△ '최고의 분석'(다코인 앱) 결과를 BTC·ETH 앱에 옮겨 보기 — 후보 32가지 · 확인 시각 (12-20)", expanded=False):
    st.markdown("""
**기획**: 다코인 스크리너 앱('최고의 분석')에서 통과했거나 유망했던 규칙을 이 앱(4시간 추세·파동 2/¼)에 그대로 옮겨, 결과를 보기 전에 판정 기준을 적어 두고 한 번만 시험 (사전 등록 b9395570…). 기준은 지금 앱과 같은 위험·같은 낙폭에서 비교.

| 옮긴 것 (다코인 앱 결과) | 이 앱에서 (같은 위험, 앱 대비 · 앞 / 뒤) | 판정 |
|---|---|---|
| 펀딩 쏠림 위험 ½ (통과) — 3일 평균이 롱인데 연 +20% 넘거나 숏인데 −20% 아래 | +0.5%p (−6.4 / +3.2), 7년 중 4년 · 기준 10~40%·배수 0~¾ 16가지 중 앞이 + 인 것 없음 | 탈락 |
| 펀딩 쏠림 + 미결제약정 급증 ×¼ (다코인 앱에서 가장 나빴던 조합) | +2.6%p (2022~만, 6년 중 5년, t 1.3) | 탈락 (기간 짧음) |
| FOMC 시간대 위험 ½ (12시간 전~4시간 뒤) | +0.2%p (−1.5 / +2.2), 11년 중 5년 | 탈락 |
| 유형별 켈리 비중 (통과) → 롱·숏별 · 코인별 켈리로 | 롱·숏 −6.9%p · 숏 ×¾ +1.1%p (뒤 −0.5) · 코인별 −1.7%p | 탈락 |
| 온체인 바닥권(가격 < 실현가격) 숏 ½ | +1.1~1.2%p, 11년 중 7~10년 · 같은 낙폭 2022~ 조금 나빠짐 | 탈락 |
| BTC 150일선 반대쪽 ½ · ETH 50일선 | −1.7 ~ −0.4%p | 탈락 |
| ETH만 빠른 추세 (기간 ×⅔) | −3.2%p (−9.2 / +3.5) | 탈락 |

- **왜 안 옮겨지나**: 다코인 앱은 '진입 신호 하나하나'의 질을 거르는 구조라 쏠림·이벤트 필터가 먹혔지만, 이 앱은 변동성으로 크기를 맞추며 추세를 계속 들고 가는 구조. 펀딩 쏠림은 강한 추세와 같이 오고(이 앱은 거기서 범), FOMC·바닥권 같은 위험은 변동성 맞춤이 이미 줄여 줌. 롱·숏을 다르게 주는 켈리는 과거 '롱이 낫다'를 배웠다가 2022년 뒤 숏 수익을 깎음.

**옮겨지는 교훈 — 확인 시각** (다코인 앱: '새벽 신호까지 잡기'가 가장 큰 지렛대)

| 확인 시각 | 연 성장 (배율 3) | 최대 낙폭 (전체 / 2022~) | 90일 하위 5% |
|---|---|---|---|
| 4시간 마감 6번 모두 (지금 가정) | +180% | −33% / −29% | −15.4% |
| 한국 1·5시 건너뜀 | +180% | −42% / −39% | −17.9% |
| 1시까지 보고 5시만 건너뜀 | +184% | −38% / −33% | −16.1% |
| 1시 건너뛰고 5시에 확인 | +169% | −35% / −30% | −17.2% |
| 9·21시만 | +170% | −42% / −38% | −20.3% |
| 1·5시 건너뛰고 21시에 ×½로 줄여 자기 | 더 낮음 (같은 낙폭 2022~ +108%) | — | — |

- 새벽을 건너뛰어도 **평균 수익은 같지만, 급락장의 낙폭이 깊어짐** (2022년 한 해 −29% → −39%가 대부분 · 2024-05-20 ETH ETF 소식, 2022-11-08 FTX 같은 밤사이 급변에서 손해). 같은 낙폭으로 맞추면 2022~ 연 +168% → +112%.
- **한국 1시 마감까지 보고 자면 대부분 지켜짐** (90일 하위 5% −16.1%로 거의 같고, 최대 낙폭은 −33%로 조금 깊음). 자기 전에 미리 줄여 두는 건 수익만 깎음.
- 다코인 앱과 같은 결론: 새로운 지표보다 **정해진 시각을 빠짐없이 실행하는 것**과 **배율(위험 크기)**이 수익을 가장 크게 바꿈. 배율은 검증판 60일 뒤 판단 그대로.

**결론 — 매매 규칙은 바꾸지 않음** (판정 통과 0개 · 교차 확인: 새벽 건너뛰기는 다른 방식으로 다시 계산해 같은 값).
""")

with tab_info.expander("△ 1일 앞 예측 — 재료 320개 · 유명 규칙 38개 · 조합 40여 개 (12-20)", expanded=False):
    st.markdown("""
**기획**: 매일 한국 9시(UTC 0시)에 **그때까지 공개된 자료만으로** 다음 24시간 방향을 맞힘. 자료마다 공개 시각에 맞춰 늦춤 (미국·아시아 시장·금리는 다음날, ETF 순유입은 이틀 뒤, 바이낸스 지표는 그날이 끝난 뒤). BTC·ETH 2016-07~2026-12-06.
재료 14묶음 320개: 차트 모양·캔들·지지저항·추세선·지표 27종·장중 세션·CME 틈 · ETF 순유입 · 토탈2·3·BTC/ETH 도미넌스·테더 도미넌스·스테이블 공급 · 펀딩·미결제약정·롱숏 비율·테이커·베이시스·코인베이스 프리미엄·**청산맵 대용**(5분마다 늘어난 미결제약정을 레버리지 10~100배 청산 가격에 쌓음) · 공포탐욕·DVOL · 미국 주식·나스닥·반도체·채굴주 8개·코인베이스·MSTR · 금·금 ETF·은·유가·구리·가스 · 미 국채 2·5·10·30년·장단기차·실질금리·달러·엔 · VIX·MOVE · 아시아 주식 · 연준 순유동성 · FOMC·요일·옵션 만기.

**① 재료 하나씩** (다음 하루 수익과의 순위상관 IC · 시간만 민 가짜 200번과 비교)

| 항목 | 가장 센 재료 | IC | 2022~ (BTC / ETH) |
|---|---|---|---|
| 지표 | 일목 구름 위·아래 | +0.051 | +0.018 / +0.023 |
| 추세선 | 20일 기울기 | +0.050 | +0.006 / +0.012 |
| 테더 도미넌스 | 어제 변화 (오르면 다음날 반등) | +0.050 | +0.036 / +0.025 |
| 토탈2·3 | 어제 변화 (되돌림) | −0.048 | −0.041 / −0.025 |
| 요일 | 목요일 | −0.051 | −0.065 / −0.072 |
| 장중 세션 | 하루 평균가 대비 종가 | −0.043 | −0.024 / −0.035 |
| 미결제약정·롱숏 | 미결제약정 크기 | −0.040 | −0.042 / −0.041 |
| 코인베이스 프리미엄 | 프리미엄 | +0.037 | +0.037 / +0.051 |
| 금리 | 실질금리 5일 변화 | −0.033 | −0.064 / −0.058 |
| 펀딩·청산맵·ETF·금·유가·주식·채굴주·도미넌스 | — | 0.01~0.03 | 우연 범위 |

- 320개 중 두 코인 모두 우연 밖 23개, 앞(~2021)·뒤(2022~)·두 코인 부호까지 같은 것 19개 → **320개를 함께 보정하면 0개**. 가장 센 것도 IC 0.05 = 적중률 51~53% 수준.

**② 유명 규칙 38개** (상승장 몫(그해 평균)을 뺀 뒤 · 날짜 덩어리 부트스트랩 t)
- **반대로 틀림**: RSI 과매수 숏·과매도 롱 (t −2.6~−2.8) · 볼린저 밖 반대 (−2.6) → 하루 단위로는 과열이 **이어짐**.
- **효과 없음**: CME 틈 메우기 (−1.0) · 공포탐욕 반대 (+0.6) · 청산 물량 쪽으로 끌림 (+0.6) · 채굴주 선행 (−0.1) · 나스닥·금·달러 따라가기 (−0.6~+1.1) · ETF 순유입 따라가기 (+1.4) · 코인베이스 프리미엄 (+1.0, 그냥 셌을 때 t 3.1은 상승장 몫) · 펀딩 극단 반대 (+0.8) · 망치형·장악형 캔들 (−0.2~−0.1) · FOMC 당일 숏 (−1.4, 오히려 오름).
- **남은 것**: 군중 롱숏 비율 극단 반대 (+4.0, 2022~만) · 목요일 약세 (−0.16σ, t −3.0, 11년 중 9년 약세) · 20일 돌파·추세선 돌파 (+2.8~3.0 — 앱이 이미 쓰는 추세 정보).

**③ 조합·비중·설정** (해마다 그 전 자료로만 배워 2019~2026 예측 · 앱 80% + 하루 매매 20% 섞기, 같은 위험)

| 방법 | 밖 자료 IC | 적중 | 섞기 (2019~21 / 2022~) | 이긴 해 |
|---|---|---|---|---|
| 능형회귀 · 재료 전부 | +0.049 | 51.3% | +10.5%p (+19.6 / +5.0) | 7/8 |
| 추세 재료 뺀 전부 | +0.039 | — | +7.7%p (+7.9 / +7.5) | 5/8 |
| 코인 구조·파생만 | +0.042 | — | +7.4%p (+14.5 / +3.1) | 6/8 |
| 도미넌스·스테이블 + 요일 | +0.042 | — | +7.8%p (+13.1 / +4.6) | 7/8 |
| 거시·일정만 | +0.023 | — | +3.6%p (−1.3 / +6.6) | 4/8 |
| 가격·지표·캔들만 | +0.023 | — | −2.3%p (+13.4 / −11.8) | 3/8 |
| 재료 IC 비중 평균 | +0.031 | 50.7% | +0.2%p | 5/8 |
| 부스팅 나무 · 재료 전부 | +0.002 | 50.4% | −4.1%p | 3/8 |

- 가장 좋은 능형회귀도 **다중 검정 p 0.17** (후보 42개) · **같은 낙폭(−33%)으로 맞추면 2022~ 연 +168% → +144%로 나빠짐** → 관문 탈락. 앱에 확인 신호로 얹기는 비용 2배면 +2.4%p로 무너짐.
- 재료를 많이 넣을수록 나빠짐: 부스팅 나무는 잡음을 외워 0. 섞은 정답(가짜)으로 같은 시험 → IC −0.002 (정상).
- 교차 검토: 미래 정보 누설 없음 (자료마다 '같은 날 정답'과 상관 |0.06| 이하, 완전 예지 신호를 넣으면 정확히 그날 4시간봉 6개에만 붙음). 빠진 것: 환율(엔·유로)은 하루 더 묵은 값, FRED 실업수당·금융 스트레스·재무부 잔고는 못 받음 → 결론에 영향 ±0.005 안쪽.

**④ 남은 후보 — 군중 롱숏 비율 극단 반대** (바이낸스 계정 수 롱/숏 비율의 90일 z가 ±1.3을 넘으면 그 반대 쪽으로 앱 크기 ×(1±¼))
- 2022~2026: 설정 36가지 모두 + · 기준 설정 +5.3%p (5년 중 4년, t 2.0) · 다중 검정 p 0.049 · 같은 낙폭에서도 나음 (+168% → +182%).
- 약점: **하루만 늦게 써도 +2.9%p, 이틀이면 0** · **비용 2배면 −1.0%p** · 자료가 2021-12부터라 '2021년까지' 확인 불가 · 바이낸스 원자료는 다음날 한국 16시께 공개 (OKX 비율은 BTC 상관 0.94, ETH 0.31).
- 성격: 떨어진 뒤 군중이 롱으로 쏠리면 숏 (지난 7일 수익과 상관 +0.7, 앱 방향과 같은 쪽 72~81%) — 다만 어제·7일 수익을 빼고도 효과가 남고, **신호가 처음 켜진 날 효과가 가장 큼** (교차 검토: 누설 아님, 빨리 사라지는 성격).
→ **그림자 후보**로 등록, 2027-03-01 정기 재검증에서 새 자료로 판정. 목요일 약세도 함께 기록 (이유가 없는 달력 효과라 규칙 45개 중 우연일 수 있음).

**결론 — 매매 규칙은 바꾸지 않음**
- 하루 앞은 무엇을 몇 개 섞어도 51~53% (기간별 전망 표의 1일 51.4%와 같은 수준). 비용을 내고 매일 방향을 바꿀 만큼의 정보가 없음.
- 실전 교훈: 'RSI·볼린저 과매수라서 숏'은 하루 단위로 손해 · CME 틈·청산맵·공포탐욕으로 다음날 방향을 점치지 않기 · 4시간 앱 방향을 하루 전망으로 뒤집지 않기.
""")

with tab_info.expander("△ 기간별 차트(2시간~3달)로 예측·매매 비교 — 봉 길이 8가지 · 섞기 · 예측 기간 9가지 (12-19)", expanded=False):
    st.markdown("""
**기획 — 세 가지 질문**
① 같은 규칙을 2시간~1주 봉으로 돌리면 4시간보다 나은 봉이 있나 ② 여러 봉 길이를 섞으면 나아지나 ③ 앱 방향과 AI는 2시간~3달 중 어느 기간을 가장 잘 맞히나.
1달·3달 봉은 11년에 130·44개뿐이라 규칙을 돌릴 수 없어 ③(그 기간 뒤 방향 맞히기)으로 봄. 자료: 코인베이스 1시간봉 2016-07~2026-12를 다시 묶음.

**① 봉 길이** (추세+호흡 핵심만 — 흐름 정렬·파동·돈의 흐름은 4시간 전용이라 모두 뺀 같은 조건 · 같은 위험 · 4시간 대비)

| 봉 | 샤프 (~2021 / 2022~) | 4시간 대비 | 이긴 해 | 방향 바뀜 |
|---|---|---|---|---|
| 2시간 | 1.70 (2.33 / 1.05) | −10.7%p | 3/11 | 연 101번 |
| **4시간 (지금)** | **1.92 (2.59 / 1.22)** | — | — | 연 68번 |
| 6시간 | 1.82 (2.39 / 1.19) | −5.1%p | 4/11 | 연 52번 |
| 8시간 | 1.85 (2.38 / 1.23) | −3.4%p | 5/11 | 연 45번 |
| 1일 | 1.48 (2.26 / 0.69) | −21.7%p | 3/11 | 연 24번 |
| 2일 | 1.14 (1.56 / 0.68) | −38.9%p | 2/11 | 연 18번 |
| 3일 | 1.22 (1.77 / 0.52) | −35.4%p | 4/11 | 연 16번 |
| 1주 | 0.59 (0.98 / 0.19) | −66.6%p | 2/11 | 연 11번 |

- 4시간이 가장 좋고 8시간이 거의 같음. 봉이 길수록 신호가 늦어 되돌림을 크게 맞고(1일 봉 배율 3 낙폭 −55%, 3일 −80%), 짧으면 잡음 매매가 늘어남.
- **봉 시작 시각 운이 큼**: 8시간 봉은 시작 시각(UTC 0·2·4·6시)에 따라 샤프 1.36~1.85, 1일 봉은 1.32~1.59 — 모두 4시간보다 낮음. 4시간 봉은 2시 기준으로 옮겨도 1.92로 같음 → 4시간은 시작 시각 운이 작음.
- 추세만(호흡 뺌)으로 보면 2시간 봉이 4시간보다 +5.8%p지만, 그래도 지금 핵심(추세+호흡 4시간, 1.92)보다 낮은 1.80이고 2시간마다 손으로 주문해야 함.

**② 섞기** (같은 비중 · 같은 위험 · 4시간 대비)

| 조합 | 샤프 | 차이 | 이긴 해 | t |
|---|---|---|---|---|
| 4시간 + 4시간(2시 기준) | 2.00 | +4.3%p | 5/11 | 0.96 |
| 4시간 + 8시간 | 1.96 | +2.2%p | 7/11 | 0.49 |
| 2·4·8시간 | 1.96 | +2.0%p | 6/11 | 0.40 |
| 4시간 + 1일 | 1.82 | −4.9%p | 4/11 | −0.82 |
| 지금 앱 80% + 1·2·3일 봉 20% | — | +0.1%p (앞 +5.1 / 뒤 −5.5) | 6/11 | 0.02 |

- 처음 계산에서는 '앱 80% + 1·2·3일 봉 20%'가 **+19.7%p (10/11년, t 3.05)** 로 크게 좋아 보였음. 그런데 교차 검토에서 **계산 실수**가 나옴: 1일 이상 봉의 손익을 '봉이 끝나는 날'에 몰아 넣어 하루 이상 밀렸고, 그래서 앱과의 상관이 0.3으로 낮게, 주머니 흔들림이 작게 재졌음. 손익을 실제로 생긴 시각(1시간 단위)으로 고치니 상관 0.62, 효과 +0.1%p · **2022년 뒤 −5.5%p** → 채택 근거 없음. 다중 검정(p 0.004)도 후보 12개가 같은 실수를 공유해 거르지 못했음 → 채택 관문에 '날짜 기준 점검'을 넣음.
- 2시 기준 4시간을 반씩 섞는 것(+4.3%p)은 4시간마다 두 번(예: 9시·11시) 주문해야 하고 t 0.96으로 우연과 구별이 안 됨.

**③ 기간별 예측력** (4시간 마감마다 그 기간 뒤 방향 · 앱 방향은 2016~ · AI는 해마다 그 전 자료로만 다시 배운 2019~)

| 기간 | 앱 방향 맞힘 (전체) | 앱 · 강한 신호일 때 | AI 맞힘 | AI 위험당 수익 |
|---|---|---|---|---|
| 2시간 | 50.9% | 52.1% | 53.8% | +0.009 |
| 6시간 | 51.0% | 52.2% | 53.2% | +0.018 |
| 8시간 | 50.9% | 52.4% | 52.9% | +0.018 |
| 1일 | 51.4% | 52.8% | 53.1% | +0.023 |
| 2일 | 52.1% | 55.1% | 52.4% | +0.034 |
| 3일 | 52.6% | 55.5% | 53.0% | +0.057 |
| 1주 | 53.0% | 54.5% | 51.7% | +0.048 |
| 1달 | 53.0% | 58.7% | 49.2% | −0.073 |
| 3달 | 54.8% | 58.8% | 47.2% | −0.160 |

- **앱은 '며칠~몇 달 흐름'을 잡는 도구**: 몇 시간 뒤는 동전 던지기(51%), 신호가 강할 때 1달·3달 뒤는 59%. 4시간 봉은 그 흐름에 늦지 않게 타고, 틀리면 빨리 내리는 '실행 간격'.
- **AI는 반대**: 하루 이하에서만 약간(53%), 1달·3달은 오히려 틀림(47~49%) — 짧은 잡음 쪽 정보라 비용을 이기기 어려움 (△ AI 예측 시험 참고).
- 1달·3달은 겹치지 않는 표본이 약 250·80개라 숫자는 참고 수준.

**결론 — 매매 규칙은 바꾸지 않음**
- 4시간 봉이 가장 좋고, 다른 봉 길이를 섞어도 같은 위험에서 나아지지 않음.
- 화면에 넣은 것: 코인별 '△ … 자세히' 안에 **기간별 전망 표** (지금 방향이 2시간~3달 뒤 맞았던 비율, 지금 신호 강도별) — 주문엔 안 씀. 마감 직후 반대로 움직여도 몇 시간 결과로 판단하지 않게 돕는 용도.
- 채택 관문 보강: ① **같은 낙폭 시험** — 같은 흔들림(샤프)만 보면 '틀렸을 때 오래 버티는' 방법이 좋아 보일 수 있어, 최대 낙폭·90일 하위 5%를 같게 맞춰도 2022년 뒤가 나빠지지 않아야 함. 이미 채택한 파동 2/¼는 통과 (낙폭 −33% 맞춤 2022년 뒤 연 +118% → +168%, 해마다 7/9). 그림자 후보 중립 구간·AI는 최대 낙폭 기준 2022년 뒤 같음(+168%↔+168%·+167%), 90일 하위 5% 기준은 나음 → 2027-03-01 판정에 같이 봄. ② **손익 날짜 기준 점검** — 봉 길이가 다른 방법을 비교할 때 손익이 실제로 생긴 날에 들어가는지.
""")

with tab_info.expander("△ AI(기계학습) 예측 시험 — 8년 걷기 시험 (12-19)", expanded=False):
    st.markdown("""
**계기**: 중학생 개발자의 'AI 트레이더'(사회적 변수로 주가 변동 예측, SK하이닉스 흐름을 비슷하게 맞춤 — SBS 영재발굴단 12-16 방송). 방송에는 검증 방법·정확도 숫자가 나오지 않음.

**'차트를 맞췄다'의 함정**: '내일 가격 = 오늘 가격'이라는 지능 없는 예측도 2025년 뒤 BTC 일봉 가격 R² 0.988 · 상관 0.994로 그래프가 거의 겹침 — 그런데 오르내림 정보는 0. 그래서 가격 그래프가 아니라 **처음 보는 기간의 방향 적중률과 비용 뒤 수익**으로 재야 함.

**우리 방식으로 시험**: 4시간 마감마다 재료 30개(여러 기간 수익·추세·호흡·변동성·효율비·ADX·일/주 흐름·파동·거래량·상대 코인·시간·요일)로 '다음 하루 오를까'를 배움. 해마다 1월에 그 전 자료로만 다시 배워 그해를 예측 (2019~2026 = 처음 보는 자료).

| 방법 | 다음 하루 적중률 | 앱에 확인 신호로 (×0.5~1.5) | 2019~21 / 2022~ | 이긴 해 |
|---|---|---|---|---|
| 지금 앱 방향 (참고) | 50.7% | — | — | — |
| **부스팅 나무** | **53.2%** | **+10.0%p** (t 1.98) | **+21.3 / +3.0** | **7/8** |
| 로지스틱 회귀 | 52.1% | −0.2%p | +12.3 / −7.7 | 5/8 |
| 정답을 섞어 학습 (누설 점검) | 51.3% | −2.5%p | −0.1 / −3.9 | 4/8 |

- 부스팅 나무는 앱과 상관 0.03 — 앱(7~90일 추세)과 다른 '다음 하루' 정보를 잡음. 주로 상대 코인·자기 코인의 1일 수익, 변동성, 요일.
- 설정 이웃 10가지 모두 +9.4~+13.1%p (t 1.8~2.6) → 설정 운은 아님.
- **하지만 최근이 약함**: 2022년 뒤 +3.0%p · 비용 2배면 +0.1 · 3배면 −2.9 · ETH만 2022년 뒤 −8.0 · 2026년 −9.9%p (배율 3) · 매매량 1.5배.
- → 지금은 넣지 않음. 12-18까지 자료로 배운 모델을 **고정해 저장**(research/ml_frozen_20261218)하고, 2027-03-01 재검증 때 12-19 뒤 처음 보는 자료로만 판정. 그때 비용 2배에서도 플러스면 앱 반영을 검토.
""")

with tab_info.expander("△ ETH 잦은 뒤집기 · 중립 구간 후보 (12-18)", expanded=False):
    st.markdown("""
**계기**: 12-08~12-18 ETH 방향 뒤집기 3번 · 손익 −37 USDT (자본 2,000 · 배율 3 · 비용 전) / BTC 2번 · +22 USDT. 30~90일 추세는 내내 하락인데 4시간 반등(호흡)이 강해질 때마다 점수가 0 근처로 와서 작은 롱 ↔ 작은 숏을 오감.

**지금 설정은 흔들림·큰 변동성에서 손해 보는 구조가 맞음** — 효율비 하위 20% 기간이 손익의 −9~−18%, 변동성 평소 2배 이상에서는 적중률 50%. 다만 흔들림을 거르는 규칙 25가지는 큰 추세의 출발까지 같이 걸러서 모두 손해였음 (12-16).

**새 후보 — 중립 구간**: 추세·호흡 합친 점수가 0 근처(|d| < 폭)면 작은 포지션 대신 쉼. 점수 0.2 안팎은 다음 하루 수익이 위험당 −0.04로 마이너스였던 구간 (12-14 분석).

| 폭 | 같은 위험 연 성장 차 | 앞 (~2021) / 뒤 (2022~) | 이긴 해 | t |
|---|---|---|---|---|
| 0.1 | +2.7%p | +1.3 / +4.2 | 5/11 | 0.79 |
| **0.15** | **+6.7%p** | **+5.3 / +8.3** | **7/11** | **1.58** |
| 0.2 | +5.5%p | +5.8 / +5.1 | 7/11 | 1.15 |
| 0.25 | +4.6%p | +4.1 / +5.3 | 7/11 | 0.91 |
| 0.3 | −4.0%p | −5.0 / −3.0 | 3/11 | −0.69 |

- 0.15: 비용 2배 +6.7 · 한 봉 늦게 +5.8 · BTC만 +5.2 · ETH만 +7.2%p, 모두 앞·뒤 + · ETH 직접 뒤집기 연 60번 → 18번.
- **하지만 채택 기준 미달**: 해마다 그때까지 자료로 폭을 고르면 9년 합 −3.5%p (5/9년 승) · 횡보 후보 50개와 함께 본 다중 검정 p 0.76 · 해마다 ±10~18%p로 흔들림.
- → 지금은 바꾸지 않고 **그림자 기록**(실매매 없이 나란히 기록, △ 내 수익 기준 점검판 아래)으로 12-18부터 처음 보는 자료를 쌓아 2027-03-01 정기 재검증 때 판정.
- 7일 추세 빼기 −1.8%p · 큰 추세와 반대면 쉼 +0.2%p — 넣지 않음.
""")

with tab_info.expander("△ 기준 관리 — 언제·무엇을 바꾸나 · 경보 단계 · 자동 기록 (12-16)", expanded=False):
    st.markdown("""
**① 설정을 얼마나 자주 다시 고르나** (설정 54개 = 파동·완충·추적 거리·호흡 비중 · 2018~2026 걷기 시험 · 같은 위험 · 배율 3)

| 고르는 방식 | 연수익 | 샤프 | 설정 바뀐 횟수 |
|---|---|---|---|
| 2017년 말에 한 번 고르고 고정 | +130% | 1.48 | 0 |
| 매달 · 지난 1년 성적 1등 | +136% | 1.49 | 58 |
| 매달 · 지난 2년 1등 | +152% | 1.60 | 32 |
| **분기마다 · 지난 전체 1등** | **+151%** | **1.62** | **7** |
| 매달 · 지난 전체 1등 | +156% | 1.64 | 9 |
| 1년마다 · 지난 전체 1등 | +150% | 1.62 | 2 |
| (참고) 지금 설정 — 2026년에 사후로 고른 값 | +154% | 1.67 | 0 |

- **자료가 쌓일수록 다시 고르는 건 도움** (한 번 고정 대비 연 +20%p 안팎 — 후보 54개 자체를 전체 기간을 보고 만들었고, '한 번 고정'은 1.5년 자료로 고른 것이라 상한으로 읽기). 단 **최근 1년만 보고 고르면 거의 효과 없고** 설정만 자주 바뀜 → 항상 **전체 기간**으로 판단.
- 주기는 매달·분기·1년이 비슷 → **분기마다(3·6·9·12월)** 로 충분.

**② 무엇을 바꾸나 — 설정값은 시기마다 1등이 바뀜**
- 2년 구간 5개의 1등 설정이 매번 다르고, 구간끼리 순위 상관 +0.17. 지금 설정은 구간별 6~40등이지만 1등과 샤프 차이 0.05~0.23뿐.
- 설정값 하나하나의 영향(나머지 평균)도 작음: 파동 1.93↔1.98 · 완충 1.95~1.98 · 추적 거리 1.95~1.97 · 호흡 비중 1.90~2.01.
- → 숫자 미세 조정으로 얻을 것은 적고, 잡음을 쫓기 쉬움. 바꿀 때는 앞(~2021)·뒤(2022~) 둘 다 나아지고 다중 검정·교차 검토를 통과한 것만 (12-19부터 같은 낙폭 시험 포함).
- 수익을 가장 크게 바꾸는 건 설정이 아니라 **배율(검증판 통과 → 4, 다시 확인 뒤 5) · 체결(지정가·제때) · 자본 갱신 · 입금**.

**③ 경보 단계 — 오경보와 감지 시간** (지금 앱 손익을 30일 덩어리로 섞은 경로 · 처음 2년은 우위 그대로, 그 뒤 우위가 줄어든 세계)

| 단계 | 조건 | 우위 그대로일 때 1년 안 오경보 | 우위가 사라지면 걸리는 시간 (중앙) | 할 일 |
|---|---|---|---|---|
| 주의 | 90일 11년 하위 10% 또는 낙폭 하위 5% | 91~97% (매년 옴) | 1달 | 없음 |
| 점검 | 90일 하위 2.5% 그리고 180일 하위 10% | 37~54% (11년 중 4개 해) | 2.9~3.4달 (절반이면 5~6.5달) | 재검증 앞당김 |
| 경고 | 180일 −20% 아래 | 21~36% (11년 중 2022년) | 4.3~4.9달 (절반이면 8~9달) | 최대 배율 3으로 · 재검증 통과 전 올리지 않음 |

- 오경보 범위: 앞 숫자 = 11년 손익으로 섞은 세계, 뒤 숫자 = 2022년 뒤 손익(샤프 1.7)으로 섞은 세계 — 11년 백테스트는 사후에 고른 설정이라 실전 오경보는 뒤 숫자 쪽에 가까울 것.
- '우위 0' 세계는 배율 3에서 비용·펀딩으로 연 −15% 안팎 지는 세계 기준.
- 우위가 완전히 사라져도 알아채는 데 몇 달이 걸림 → 그 사이 손실은 **낙폭 바닥 규칙**(계좌 낙폭이 커지면 배율 자동 축소)이 막음.
- 경보가 떠도 기준은 바로 바꾸지 않음 — 우위가 그대로인 세계에서도 자주 뜨기 때문. 바꾸는 건 재검증 통과 대안이 있을 때만.
- 1년 손실 규칙은 오경보 14%로 더 조용하지만 앱 시세가 약 266일치라 지금은 180일 규칙을 씀.

**④ 자동 기록 (△ 내 수익 탭)**
- **앱 추천 기록**: 최근 90일 앱 거래(방향·시작/끝·손익·크기)를 시세에서 매번 다시 계산 — 저장이 필요 없음.
- **내 체결 기록**: '카드대로 체결함'이나 '내 실전 포지션'을 고쳐 '적용'할 때마다 시각·전후 포지션을 저장 → 그때 앱 방향과 일치 여부·마감 뒤 걸린 시간을 보여 줌 ('비트겟과 맞췄음'·평단만 고친 줄은 통계에서 뺌). 저장할 때 Gist·파일에 있던 기록과 합쳐서 지워지지 않게 함. Gist를 설정해야 앱이 다시 켜져도 남음.
- **변경 기록**: 설정을 바꾸거나 검토한 날·내용·근거 (아래 펼침) — 기준 점검판이 마지막 변경일을 보여 줌.
- **손익 흔들림**: 30일 연환산 변동성(배율 3) 11년 중앙 42% · 상위 10% 79% · 상위 2.5% 124% → 넘으면 점검판에 표시.
""")

with tab_info.expander("△ 변경 기록 — 설정을 바꾸거나 검토한 날", expanded=False):
    try:
        with open(STATE / "changes.json", encoding="utf-8") as _fh:
            _chg_df = pd.DataFrame([c_ for c_ in json.load(_fh) if isinstance(c_, dict)])
        _chg_df = _chg_df.rename(columns={"date": "날짜", "kind": "종류", "what": "내용", "before": "전", "after": "뒤", "evidence": "근거"}).sort_values("날짜", ascending=False)
        st.dataframe(_chg_df, hide_index=True, width="stretch")
    except Exception:
        st.caption("state/changes.json이 없습니다.")

with tab_info.expander("△ 판단 기준 체계 — 맞히기·손실 제한·이익 키우기·기준 유지/변경 (12-16)", expanded=False):
    st.markdown("""
| 단계 | 앱에서 하는 일 | 근거 |
|---|---|---|
| ① 방향 맞히기 | 7~90일 추세 5개 + 4시간 호흡 → 큰 흐름 정렬 · 파동 | 적중률은 51~54%가 한계 (변동성 2배 이상이면 50%) — 지표 조합 54개·짝 120개도 못 넘음 |
| ② 틀렸을 때 손실 작게 | 신호가 뒤집히면 바로 반대로 · 변동성이 크면 크기 자동 축소 · 계좌 낙폭이 크면 배율 축소(낙폭 바닥) | 거래당 평균 손실 −0.8% (배율 3) · 최대 −8.2% |
| ③ 맞았을 때 이익 크게 | 추세가 확인될수록 신호가 커짐 · 이익은 2ATR 되돌림까지 들고 감, 그때 절반만 익절 | 평균 이익 +4.5% · 최대 +74% · 상위 10% 거래가 총이익의 133% |
| ④ 기준을 계속 쓸지 | △ 내 수익의 기준 점검판: 최근 90·180일 앱 기록을 11년 분포와 비교 → 정상·주의·점검·경고 | 바꾸는 규칙을 미리 정해 둠 (아래) |

- **승률 33%인데 버는 이유**: 손익비 5.6배 (11년 거래 1,392번 · 이익합 ÷ 손실합 2.78). '적중률 올리기'를 겨냥한 규칙은 대개 손익비를 깎음 — 3ATR 목표 익절은 승률 33→36%지만 손익비 5.6→4.2배로 연 −3.0%p · −1ATR 손절은 손익비 6.5배지만 승률 29%로 연 −11.4%p.
- **기준 바꾸는 규칙**: ① 몇 주·몇 달 손실로는 바꾸지 않음 (90일 손실 구간은 11년 중 14%) ② 분기마다 한 번 재검증 ③ 2021년까지·2022년 뒤 둘 다 나아야 하고, 11년 중 7년 이상 이기고, 여러 후보를 함께 본 다중 검정과 교차 검토를 통과할 때만 채택 — 12-19부터 **같은 낙폭으로 맞춰도(최대 낙폭·90일 하위 5%) 2022년 뒤가 나빠지지 않을 것**과 **손익 날짜 기준이 앱과 같은지 점검**을 더함 ④ 체결 문제(실전 검증판)와 시장 우위 문제(기준 점검판)를 따로 봄.
- **부진 뒤 성적 (11년)**: 90일 기록이 하위 10%였던 뒤 180일 중앙 +104%, 플러스 88% · 하위 2.5% 뒤 +139%, 플러스 89% — 부진할 때 기준을 버리면 그 뒤 회복을 놓치기 쉬움.
""")

with tab_info.expander("△ 횡보·흔들림 손실 줄이기 재검토 — 25가지 × (두 코인 / ETH만) (12-16)", expanded=False):
    st.markdown("""
**계기**: ETH 12-12 21시 롱(1,463) → 12-15 13시 숏(1,380). 30~90일 추세는 내내 하락인데 4시간 반등 흐름(호흡)이 이겨 잠깐 롱이 됨. 최근 7일 효율비 0.07 (한 방향 1 · 제자리 흔들림 0).

**결론**: 흔들림을 거르는 규칙 25가지 모두 지금 앱보다 낫지 않음 → 그대로 둠. 흔들림 손실은 큰 추세를 잡기 위한 보험료.

| 거르기 | 두 코인 모두 (같은 위험 연 성장 차) | ETH만 |
|---|---|---|
| 효율비 낮으면 크기 ½ (7·14·30일, 5가지) | −2.5 ~ −9.2%p | −1.8 ~ −6.9%p |
| 효율비 낮으면 호흡 끄기 (4가지) | −5.2 ~ −11.2%p | −2.4 ~ −6.0%p |
| 초피니스 > 61.8 이면 ½ | −0.3 / −0.5%p | −0.2 / −0.1%p |
| ADX < 20·25 이면 ½ | −2.8 / −5.5%p | −1.3 / −3.7%p |
| 30일 범위 가운데 + 흔들림이면 ½ | −5.0%p | −4.3%p |
| 뒤집기를 2·3봉 연속 확인 뒤 | −5.0 / −7.9%p | −0.2 / −1.1%p |
| 뒤집은 뒤 2·6일 재뒤집기 금지 | −2.9 / −1.4%p | −2.3 / −1.8%p |
| 추세 비중 0.6 · 0.7 · 0.8 (호흡 줄이기) | +0.1 / −6.8 / −8.3%p | +0.4 / −4.3 / −5.5%p |
| 완충 0.25 · 0.3 (작은 변화 더 무시) | +1.2 / +1.2%p (앞뒤 갈림) | −0.9 / +2.8%p (앞 +9 · 뒤 −4) |
| 큰 추세 반대 반등은 쉼 · ½ | +0.2 / +0.8%p | +0.4 / +0.3%p |

- 50개 묶음 다중 검정(SPA) p = 0.98, 가장 높은 t 0.85 → 우연과 구분 안 됨.
- 효율비 하위 20%(흔들림) 기간 손익 몫: BTC −18% · ETH −9% / 상위 20%(한 방향) 기간이 56~60%를 벎.
- **하지만 30일 넘게 간 큰 추세의 60~67%가 '흔들림'처럼 보일 때 시작했고, 그 거래들이 전체 손익의 약 35%** → 흔들림에서 줄이면 큰 추세의 출발도 같이 줄어듦.
- 흔들림 대응은 이미 들어 있음: 변동성이 커지면 크기가 자동으로 작아짐 (지금 ETH 크기 상한은 최대치의 약 ⅙) · 작은 변화 무시(0.175) · 주문 단계 30% 허용 폭.
- 점검: 지표를 여러 시점에서 잘라 다시 계산해도 같음(미래 정보 없음).
""")

with tab_info.expander("△ 지표 조합 재검토 — 볼린저+CCI 등 54개 · 짝 120개 (12-15)", expanded=False):
    st.markdown("""
**결론**: 볼린저+CCI를 포함한 유명 조합 중 지금 앱보다 나은 것은 없고, 앱에 '확인 신호'로 얹거나 섞어도 나아지지 않음 → 앱에 넣지 않음.

**단독 성적** (방향만 조합에서, 크기는 앱과 같은 변동성 기준 · 지정가 비용·펀딩 포함 · 2016~2026 BTC·ETH 4시간봉)

| 조합 | 샤프 전체 | 2022~ | 앱과 상관 |
|---|---|---|---|
| **지금 앱** | **2.05** | **1.68** | — |
| BTC·ETH 그냥 들고 있기 | 1.00 | 0.13 | |
| 볼린저+CCI 추세 (중심선·CCI 0 같은 쪽) | 1.47 | 0.53 | 0.65 |
| 볼린저 돌파 + CCI>100 (중심선 이탈 청산) | 1.58 | 0.87 | 0.71 |
| 볼린저+CCI 역추세 (밴드 밖·CCI±100 → 중심선) | −1.87 | −1.21 | −0.71 |
| 켈트너 돌파 | 1.71 | 0.94 | 0.73 |
| 슈퍼트렌드 + EMA200 | 1.68 | 0.98 | 0.76 |
| 일목 구름 + 전환/기준선 | 1.40 | 0.65 | 0.74 |
| MACD + RSI 50 | 1.37 | 0.60 | 0.63 |
| 돈치안 20/10 (터틀) | 1.28 | 0.39 | 0.70 |
| TTM 스퀴즈 (표준식) | 0.95 | 0.31 | 0.60 |
| 파라볼릭 SAR + ADX | 0.26 | −0.17 | 0.51 |
| 볼린저+RSI 역추세 | −1.84 | −1.13 | −0.72 |
| RSI2 눌림 (코너스, 일봉) | −0.33 | −0.30 | −0.40 |

- 볼린저+CCI 설정 이웃 14개(밴드 2~2.5σ · CCI 14~50 · ±100~150)도 같은 모양 → 설정 문제가 아님. 일봉 버전 20개는 4시간봉보다 대체로 나쁨.
- **앱에 얹기** (조합이 같은 방향 ×1.5 · 반대 ×0.5): 54개 중 앞·뒤 모두 + 1개(일봉 EMA20/50+ADX, +0.8 / +2.4%p, t 0.39).
- **앱과 섞기 20%**: 앞·뒤 모두 + 1개(일봉 RSI2 눌림 +4.0 / +3.3%p) — 단독으로는 연 −8% 잃는 전략을 보험처럼 섞은 것이라 ETH에선 −3.3%p, 배율 3 그대로면 연 +180% → +127%.
- 얹기·섞기 108개 다중 검정(SPA) p = 1.00.
- **좋은 짝 찾기**: 지표 16개로 만든 짝 120개를 2021년까지 성적으로 골라 2022년 뒤에 확인 → 순위 상관 −0.04 (앞 1등이 뒤에도 좋을 확률은 동전 던지기). 앞 상위 8개의 뒤 샤프 0.52~1.13 (앱 1.68). 그나마 좋은 짝은 대부분 EMA200(긴 추세)을 포함.
- 15개 추세 조합을 모두 평균한 앙상블도 샤프 1.57 · 얹기 +0.2%p.
- 실제 비용이 3배라면 차이는 더 벌어짐: 볼린저+CCI 추세는 매매가 앱의 약 4배라 샤프 1.47 → 1.10, 앱은 2.05 → 1.88.
- 별도 에이전트 교차 검토: 데이터를 여러 시점에서 잘라 다시 계산해도 같음(미래 정보 없음) · 지표 공식은 TradingView와 같음(일목 구름 1봉 더 보수적 등 사소한 차이만).

**왜 안 되나**
- 추세형 조합은 앱과 상관 0.6~0.76 — 같은 '추세' 정보를 기간 하나로 켜고 끄는 거친 방식. 앱은 7~90일 기간 5개·호흡·큰 흐름·파동을 연속 크기로 씀.
- 역추세형(밴드 밖에서 반대로)은 코인 4시간봉에서 꾸준히 손해 — 밴드 돌파는 되돌림보다 이어짐 쪽 신호.
- 외부 연구도 같은 방향: 코인 규칙 1.5만 개 중 일부는 다중 검정 뒤 유의했지만 2018년 BTC 밖 표본에선 손실(Hudson·Urquhart 2021) · 다우 100년 연구에서도 최고 규칙을 미리 고를 수 없고 작은 비용에 이익이 사라짐(Bajgrowicz·Scaillet 2012).

**쓰는 법**: 차트의 볼린저·CCI는 지금 상황을 눈으로 이해하는 용도로만. 앱 카드와 반대여도 앱을 따름.
""")

with tab_info.expander("△ 불타기·부분익절·부분손절 재검토 — 약 120가지 (12-14)", expanded=False):
    st.markdown("""
**결론**: 추가·부분익절·부분손절의 금액과 시점은 지금 앱 그대로가 가장 좋음. 더 벌고 싶으면 **따로 불타기 하지 말고 배율 자체를 올리기** (검증판 통과 → 최대 5).

**지금 앱의 할 일은 어디서 나오나**
- **추가**: 추세 기간 5개(7~90일)·호흡이 하나씩 같은 방향으로 확인될 때마다 신호가 커짐 (30일 넘게 간 추세에서 신호 1.3~2.4배) + 변동성이 줄 때.
- **부분익절**: 최고 이익 2ATR 이상 뒤 2ATR 되돌리면 절반 (추적 익절) · 주봉·일봉까지 같은 방향이 되면 ½ (흐름 정렬) · 파동 해제 · 변동성 상승.
- **부분손절**: 따로 손절 규칙이 있는 게 아니라, 손실 중에 위 이유로 줄면 이름이 '부분손절'. 신호가 뒤집히면 전부 정리·반대 진입.
- 이익은 오래 간 추세에서 남: 3일 안에 끝난 거래가 거래 수의 64%(승률 23%, 손익 −20~−26%) · 10~90일 거래가 13%로 손익의 100~117%. 짧은 손실은 긴 추세를 잡기 위한 보험료.

**시험** (지금 앱 = 파동 2/¼ 대비 · 같은 위험으로 맞춘 연 로그성장 차 · 앞 ~2021 / 뒤 2022~ · 2016~2026 BTC·ETH)

| 바꾼 것 | 가짓수 | 결과 | 판정 |
|---|---|---|---|
| 불타기: 이익 1~3ATR마다 +¼~½ (터틀식) · 이익 비례 · 10~55일 신고가마다 | 23 | −1.2 ~ −9.2%p, 두 기간 모두 + 0개 | 나쁨 |
| 신고가 근처에서만 1.5~2배 | 8 | −1.8 ~ −9.0%p | 나쁨 |
| 눌림 추가 (1~1.5ATR 되돌림에 +½~1) | 8 | −4.1 ~ +0.6%p | 나쁨 |
| 추세 10·30일 넘으면 1.5~2배 | 4 | +2.1 ~ +4.7%p지만 뒤에서 −1 ~ −11 · 추적 익절이 걸린 봉을 빼면 0 ~ −1.8 (사실상 추적 익절을 약하게 한 것) | 나쁨 |
| 주봉·일봉 같으면 키우기 (큰 흐름 불타기) | 3 | 앞 +19%p / 뒤 −29 ~ −36%p, 배율 3 낙폭 −76 ~ −92% | 위험 |
| 처음 크게 vs 확인될수록 크게 (신호^0.5~2) | 4 | −5.5 ~ −8.1%p — 지금(직선)이 꼭대기 | 유지 |
| 계좌 최근 성적 좋으면 키우기 (30~180일) | 12 | −9.5 ~ +0.5%p | 나쁨 |
| 부분익절: 추적 거리 1.5~4ATR · 남김 ¼~¾ · 목표가 3~8ATR · 과열 · 신고가 복귀 · 끔 | 14 | 두 기간 모두 + 0개 (끄면 앞 +13 / 뒤 −12) | 지금 2ATR·½ 유지 |
| 부분손절: 진입 대비 −1~−3ATR에 ½·전부 · 3~6일 안 오르면 ½ | 16 | −0.5 ~ −11.4%p, 모두 − | 넣지 않음 |
| 작게 시작 (처음 1~3일 ½) | 2 | −0.9 / −1.6%p | 나쁨 |
| 체결 타점: 마감가보다 ¼~1ATR 유리한 지정가, 1~3봉 기다림 | 24 | '닿기만 하면 체결'이면 +0.5~+3%p → 0.05~0.1ATR 지나가야 체결이면 −0.5 ~ −14%p | 마감가 지정가 유지 |
| 방향 변동성 (상승 변동성은 롱 위험에서 뺌) | 2 | +2.1 / −4.5%p | 잡음 범위 |

- 101개 묶음 다중 검정(SPA) p = 0.92 → 지금보다 낫다고 할 것 없음. 별도 에이전트 교차 검토: 미래 정보 사용 없음(데이터를 네 시점에서 잘라 다시 계산해도 같음) · 양수로 보인 후보는 추적 익절 약화의 다른 모양이거나 낙관적 체결 가정 탓.

**불타기는 '효율 나쁜 배율 올리기'** (같은 최대 낙폭이면 배율을 올린 지금 앱이 더 범)

| 방법 | 배율 3 연수익 · 최대 낙폭 | 같은 낙폭이 되게 지금 앱 배율을 올리면 |
|---|---|---|
| 1ATR마다 +¼ 최대 2번 | +281% · −46% | 배율 4.4: +310% · −46% |
| 55일 신고가마다 +¼ 최대 3번 | +250% · −42% | 배율 4.0: +270% · −42% |
| 1ATR마다 +½ 최대 4번 | +563% · −73% (청산 미반영 · BTC 노출 최대 36배라 실제론 불가) | 배율 7.6: +698% · −73% |

**왜 안 통하나**
- 다음 하루 수익(위험 단위)은 신호가 셀수록 큼(신호 0.8~1: +0.19 · ~0.2: −0.04) → 앱은 이미 신호 크기만큼 키우고 있어 '이익 났으니 더'가 새 정보를 거의 못 더함.
- 신고가 근처는 다음 하루가 좋지만(+0.20 vs 그 밖 +0.05) 키운 몫이 첫 되돌림에 바로 깎이고 매매가 1.5~2배로 늘어 남는 게 없음.
- 전략 손익은 날짜 간 상관이 거의 0 (20일 −0.08) → 최근 손익 보고 늘리고 줄이는 규칙은 이득이 없다는 이론(Kaminski·Lo 2014)과 같음.
- 외부 연구도 같은 방향: 불타기는 이익·손실을 함께 키움(22년 국채 선물, 수익팩터 1.58 → 1.60) · 추세 매매의 부분익절은 수익과 위험 대비 수익을 모두 낮춤 · 추세 손익은 큰 움직임을 제곱으로 먹는 볼록한 구조라 이익을 일찍 자르면 그 볼록함을 잃음.

**실전 규칙**: 카드 수량 그대로, 4시간 마감 직후 마감가 근처 지정가(Post-only)로. 추가를 더 얹거나 더 좋은 가격을 기다리지 않기.
""")

with tab_info.expander("△ 흐름 정렬·파동·작은 변화 폭 재검토 — 52가지 (12-14)", expanded=False):
    st.markdown("""
**결론**: 파동만 바꿈 — **같은 방향 1.5배 → 2배 · 반대 ½ → ¼**. 흐름 정렬(1.5 · 1 · ½)과 작은 변화 폭(0.175)은 그대로.

| 묶음 | 시험 | 결과 | 판정 |
|---|---|---|---|
| 흐름 정렬 | 모두 반대 쪽 1~2배 × 모두 같음 쪽 ¼~1 (20가지) | 앞(~2021) 좋은 것은 뒤(2022~)에서 나쁨 (순위 상관 −0.96), 앞·뒤 모두 나은 것 0개 | 유지 |
| 작은 변화 폭 | 0.10~0.30 (7가지) + 변동성 비례 (5가지) | 0.225만 +3.5%p, 바로 옆 0.20·0.25는 0 근처 → 외톨이 봉우리 = 잡음 · 비례형은 더 나쁨 | 0.175 유지 |
| 파동 | 같은 쪽 1~2배 × 반대 쪽 ¼~1 (20가지) | 강할수록 좋아지는 방향이 앞·뒤에서 같음 (순위 상관 +0.81) | **강화** |

**파동 후보** (같은 위험으로 맞춘 연 로그성장 차 · 2016~2026 · 엔진은 배포 앱과 같음)

| 같은 쪽 / 반대 쪽 | 같은 위험 차 | 앞 / 뒤 | 이긴 해 | t | 배율 3 연수익 · 최대 낙폭 |
|---|---|---|---|---|---|
| 1.5배 / ½ (전) | — | — | — | — | +127% · −32% |
| 1.75배 / ¼ | +1.6%p | +0.8 / +2.6 | 8/11 | 1.59 | +153% · −32% |
| **2배 / ¼ (지금)** | **+2.4%p** | +0.6 / +4.3 | 8/11 | 1.43 | **+180% · −33%** |
| 2.5배 / ¼ | +3.1%p | | 7/11 | 1.17 | +238% · −34% |
| 3배 / ¼ | +3.3%p | | 7/11 | 0.99 | +303% · −38% |

- 2배/¼ 확인: BTC만·ETH만·비용 2배·한 봉 늦게 모두 앞·뒤 + · 해마다 '그때까지 자료로 고르기' 8년 +19%p, 6/8년 승 (대부분 2배/¼를 고름) · 같은 위험 기준 최대 낙폭 −32% → −27%, 가장 나쁜 해 −5% → −1%.
- 2.5배 이상은 흔들림만 크게 늘고 t가 떨어짐 → 2배에서 멈춤.
- **주의 ①** 52가지 전체 다중 검정(SPA) p = 0.56 → 통계로 확정된 개선은 아님. 채택 근거는 방향이 일정하고 코인·비용·지연·해마다 고르기에서 모두 + 라는 점.
- **주의 ②** 같은 배율이면 노출이 약 1.2배 → 수익도 낙폭도 커짐. 비트겟 2022-08~ 기간(대략 계산) 배율 3: 연 +185% → +247%, 최대 낙폭 −33% → −38%, 샤프 1.92 → 1.93. 목표 계획·확실성 표도 새 값으로 다시 계산함 (같은 계산법으로 비교하면 배율 3·1년 중 −30% 낙폭 겪을 확률 44% → 61%).
- 작은 변화는 두 단계로 거름: 신호 단계 0.175 (위 시험) + 주문 단계 30% 허용 폭 (12-13 시험, 아래 펼침).

(12-23 정정: 아래 표는 코인당 상한을 빼고 계산한 옛 값 — 새 값은 △ 내 수익의 '목표 계획' 표)

**검증 뒤 최대 배율 6 → 5** (낙폭 바닥 규칙 · 2,000 USDT · 월 10만원 · 2032년 말 50억 · 비트겟 2022-08~ 손익 30일 덩어리 3천 경로 · 세금 반영)

| 최대 배율 | 50억 확률 | 중앙 | 나쁜 10% | 도중 낙폭 중앙 |
|---|---|---|---|---|
| 6 (전 파동) | 56% | 78억 | 1.4억 | −46% |
| 4.5 | 60% | 96억 | 3.5억 | −43% |
| **5** | **62%** | 124억 | 2.3억 | −45% |
| 6 | 56% | 93억 | 0.2억 | −48% |

- 새 파동은 같은 배율에서 노출이 약 1.2배 → 예전 6과 같은 위험은 약 5. 6은 확률이 그대로이고 나쁜 10%가 크게 나빠짐 → 검증 통과 뒤 목표를 5로 낮춤. 지금 3에서는 2032년 50억 확률 10% → 28% (월 10만원).
- 평균 수익이 절반만 남는 세계에서는 어느 배율이든 1% 안팎 — 실전 검증판이 중요한 이유는 그대로.
""")

with tab_info.expander("△ 실전 보완 — 미체결·자본 갱신·배율 규칙 (12-14)", expanded=False):
    st.markdown("""
**① 지정가가 안 채워지면** (주문의 25%가 30분 안에 안 채워진다고 가정 · 연수익)

| 처리 | 배율 3 | 배율 6 |
|---|---|---|
| 시장가로 바꿈 (+미끄러짐) | −8%p | −31%p |
| **새 호가로 다시 지정가 → 그래도 안 되면 다음 마감에 따라잡기** | ±0 | ±0 |

**② 자본 값을 얼마나 자주 고치나** (1년 수익 중앙, 배율 3) — 매 마감 +140% · 매주 +135% · 매달 +134% · 석 달마다 +126% · **안 고침 +95%** → 일주일 넘으면 맨 위에 알림.

**③ 낙폭 바닥 규칙의 약점과 보완안** (2,000 USDT · 월 10만원 · 2032년 말 · 50억 확률 · 중앙 · 나쁜 10% 낙폭)

| 규칙 | 과거 그대로 | 절반 | 우위 없음 |
|---|---|---|---|
| 바닥 최대 6 (계획) | 56% · 73억 · −49% | 1% · 0.1억 · −50% | 0% · −51% |
| + 최소 배율 1 | 60% · 95억 · −51% | 2% · 0.3억 · −62% | 0% · **−79%** |
| + 고점을 12달만 기억 | 63% · 112억 · −57% | 2% · 0.5억 · −80% | 0% · **−94%** |

- 약점: 우위가 약하면 낙폭 −50% 근처에서 배율이 0에 가까워져 회복이 거의 안 됨(잠김).
- 보완안은 좋은 세계에서 더 벌지만 **우위가 없을 때 −79~−94%** → 채택 안 함. 대신 실전 검증판을 통과해야만 올리는 것으로 막음 (파동 2배/¼ 뒤 목표는 최대 5 — 아래 흐름 정렬·파동 재검토 펼침).

**④ 저장값 확인**: 저장이 없거나 즐겨찾기 주소의 12시간 넘은 값이면 '보류' → 비트겟과 맞추고 버튼을 눌러야 지시가 나옴 (서버가 다시 켜질 때 옛 포지션 기준 지시 방지).
""")

with tab_info.expander("△ 작은 조정은 그대로 — 30% 허용 폭 (12-13)", expanded=False):
    st.markdown("""
**왜**: 앱 목표는 USDT 크기로 정해지고, 수량은 지금 가격으로 바꿈. 자본이 커지면 최소 단위(0.0001 BTC · 0.01 ETH)가 포지션의 몇 %밖에 안 돼서
가격만 조금 움직여도 '추가 0.0001' '부분손절 0.0002' 같은 할 일이 생김 → 내 포지션 기준으로는 **할 일의 72%가 10% 미만 조정**이었음.

**규칙**: 같은 방향이고 목표와 차이가 지금 수량의 30% 미만이면 그대로. 방향이 바뀌거나, 0이 되거나, 추적 부분익절(½)처럼 30% 넘게 바뀌면 바로 따름.

**시험** (앱 신호 그대로, 자본 2,000 · 배율 3, 코인 수량 반올림, 지정가 0.02%)

| 허용 폭 | 연수익 2016~ | 2024~ | 월 체결 (BTC+ETH) | 0% 대비 이긴 해 |
|---|---|---|---|---|
| 0% (예전) | +92% | +91% | 218회 | — |
| 10% | +93% | +92% | 64회 | 7/11 |
| 20% | +94% | +91% | 59회 | 6/11 |
| **30% (채택)** | +95% | +93% | 56회 | 9/11 |
| 50% | +96% | +95% | 43회 | 6/11 (2017년 한 해 덕, 낙폭 −14%→−17%) |

→ 수익은 같거나 조금 나음(수수료 절약), 할 일은 ¼로 줄어듦. 10~30%는 모두 비슷해서 숫자 자체보다 '작은 건 무시'가 핵심.
""")

with tab_info.expander("△ 수익을 가장 크게 바꾸는 것 — 체결·실전 우위·입금 (12-11)", expanded=False):
    st.markdown("""
신호를 더 맞히는 개선은 많아야 연 +3% (그것도 확인 안 됨). 아래는 그보다 수십 배 큰 손잡이.

**① 체결 방식** (같은 앱 신호, 2016~2026, 고정 배율 · 연수익)

| 어떻게 체결하나 | 배율 3 | 배율 6 | 6년 뒤 (배율 3, 2천 USDT) |
|---|---|---|---|
| 카드대로 매 마감 · 지정가(0.02%) | +131% | +347% | 4.0억 |
| 시장가 (0.06%) | **−18%p** | **−67%p** | 2.4억 |
| 시장가 + 미끄러짐 (0.09%) | −31%p | −111%p | 1.7억 |
| 01·05시 마감 건너뜀 | ±0 | ±0 | 4.0억 |
| 마감 10~30% 놓침 (다음 마감에 따라잡음) | −0~2%p | −1~7%p | 3.8~3.9억 |
| 하루 2번 (09·21시) | −5%p | −21%p | 3.5억 |
| 한 봉(4시간) 늦게 | −11%p | −40%p | 3.0억 |
| 하루 1번 / 하루 늦게 | −28~32%p | −109~117%p | 1.6~1.8억 |

→ **지정가(Post-only)** 와 **마감 뒤 4시간 안에 체결**이 핵심. 가끔 놓치는 건 다음 마감에 따라잡으면 거의 손해 없음.

**② 실전 우위가 얼마나 남나 × 월 입금** (낙폭 바닥 최대 6 · 2,000 USDT 시작 · 환율 1,320원 · 3년에 한 번 급락·청산 반영 · 2029년부터 연 이익 250만원 초과분 22% 세금)

| 실전 / 월 입금 | 2030 말 50억 | 2032 말 50억 · 중앙 | 2034 말 50억 · 중앙 |
|---|---|---|---|
| 그대로 · 0원 | 2% | 19% · 8억 | 48% · 45억 |
| 그대로 · 100만원 | 10% | 47% · 43억 | 77% · 256억 |
| 그대로 · 200만원 | 18% | 60% · 78억 | 84% · 461억 |
| 70% · 0원 | 0% | 1% · 0.5억 | 5% · 1.1억 |
| 70% · 100만원 | 1% | 6% · 4억 | 20% · 10억 |
| 70% · 200만원 | 2% | 13% · 8억 | 31% · 19억 |
| 70% · 300만원 | 4% | 18% · 12억 | 38% · 28억 |

- '그대로'와 '70%'의 차이가 다른 모든 손잡이보다 큼. 이 중 **체결로 생기는 차이(수수료·늦음)는 내가 100% 통제** 가능 — 시장 우위가 약해지는 건 통제 불가.
- 앱 설계 뒤 구간(2022~)의 샤프는 전체의 약 80% → 실제는 '70%'와 '그대로' 사이로 보는 게 현실적.
- 세금: 2029-01-01부터 (2026-12-02 국회 통과 · 22% · 기본공제 250만원 · 손실 3년 이월). **2027~28년 두 해는 세금 없이 복리** → 이 기간의 체결 정확도가 가장 값짐. 해외 거래소 선물 적용 방식은 세무사 확인 필요.
- 절실할수록 배율을 더 올리고 싶어지지만: 고정 8은 수익이 절반이면 −50% 낙폭 100% · 청산 11% (12-04 시뮬레이션) → 목표를 가장 빨리 망가뜨리는 길. 배율은 낙폭 바닥 규칙 그대로.
""")

with tab_info.expander("△ 샤프 말고 다른 기준 22개·과적합 검정 (12-11)", expanded=False):
    st.markdown("""
**방법**: 앱·후보 24개·앱 부품 빼기 4개를 **같은 변동성**(앱 배율 3과 같은 연 변동성)으로 맞춘 뒤 비교 → 노출을 늘려 생긴 이득은 빠짐.
잡음 기준: 앱을 무작위로 흔든 가짜 40개 (크기 ±10% 잡음 20 · 후보의 바뀐 부분을 날짜만 민 것 20).

**지표 22개**: 소르티노 · 칼마 · 마틴(궤양 지수) · 페인 · 오메가 · STARR · 라체프(위/아래 꼬리) · 하루 CVaR 5% · 최대 낙폭 · 최장/평균 물속 기간 · K-비(자산곡선 곧음) · 게인투페인 · 월 승률 · 최악 월 · 스털링 · 최악 1년 구간 · 추세 포착(상승 − 하락 포착) · 국면 8칸 최악·하위 25% · 같은 변동성 성장률 · 샤프

**① 지표가 믿을 만한가** — 3가지로 시험

| 시험 | 결과 |
|---|---|
| 앞(~2021) 순위가 뒤(2022~)로 이어지나 | 22개 중 14개가 **음수** (샤프 −0.37 · 성장률 −0.49 · 스털링 −0.56), 나머지는 0 근처 (라체프·월 승률·국면 고름만 +0.3) → 앞에서 좋던 변형이 뒤에선 나빠짐 |
| 해마다 '그때까지 1등'을 골라 다음 해 쓰기 (2019~26) | 앱 그대로보다 못함: 샤프로 고르면 로그성장 −0.47 (8년 중 5년 짐, 손실 대부분 2023·2019년), 무작위로 고르면 −0.05. 22개 중 4개만 양수 (라체프 +0.44 · CVaR +0.27 · 국면 최악 +0.24 · 월 승률 +0.04) — 꼬리 지표 둘은 사실상 'MVRV 가치 구간' 후보 하나를 계속 고른 결과이고, 그 후보도 유의하지 않음 (SPA 단독 p 0.09) |
| 과적합 확률 PBO (그 지표로 1등을 고르면 밖 성장이 중간 아래일 확률) | 0.44~0.80. 0.5 아래는 국면 고름 0.44 · 국면 최악 0.47 둘뿐 (밖 이득 +1.3~1.5%). 샤프 0.63 · 칼마 0.71 · K-비 0.80 |

→ 모든 지표가 같은 문제: 후보들끼리 차이가 잡음보다 작아서 **어떤 잣대로 1등을 골라도 다음에 앱보다 낫다는 보장이 없음**. 꼬리 지표의 양수는 후보 하나에 기댄 결과, 국면 고름의 낮은 PBO는 노출 큰 국면을 피하는 성질 때문.

**② 앱보다 나은 후보가 있나** (같은 변동성 연 로그성장)
- **SPA 검정**(24개 중 하나라도 앱보다 나은가): p = **0.71** (시드·덩어리 길이 바꿔도 0.64~0.73) · Romano-Wolf 단계 검정: 모두 0.7 이상 → **없음**.
- 가장 나은 쪽: 셋 다 +5.7% (t 1.1) · EMA1.3+약한 신호 쉬기 +3.9% (t 1.0) · 가치 구간 +3.0% (t 1.3).
- 작게나마 고른 것: 약한 조합(EMA+쉬기 · 셋 다 약하게 · 쉬기+맞은 흐름)은 앞/뒤 모두 연 +2.4~3.4%, 비용 2배·한 봉 지연에도 유지 → **연 +3% 정도 나을 가능성은 있으나 확인 안 됨** (ETH만 보면 거의 0, t≈1).
- 후보들은 같은 자료를 보고 만들어 후보 쪽에 유리한데도 못 이김 → '없음'은 보수적인 결론.
- 연 +4~6% 차이를 확인하려면 자료가 30~40년 필요 → 기준의 문제가 아니라 **자료 길이의 한계**.

**③ 다른 조건에서도** (가짜 대비 z): 비용 2배 · 한 봉(4시간) 늦게 체결 · BTC만 · ETH만 모두 z −0.4~1.5 → 결론 같음.
설정 이웃: EMA 배수(1.1~1.7)·맞은 흐름(5~20일, 1~3ATR)은 완만한 고원 · 약한 신호 기준값은 0.3부터 손해(−4.5%)인 봉우리.

**④ 앱 부품을 다른 기준으로 보면**
- 파동 국면: 거의 모든 지표에서 손해 (최대 낙폭 −33% → −45%, 최악 월 z −3.3, 칼마 z −2.2) → 확실한 부품.
- 추적 부분익절·흐름 정렬: 샤프·성장률로는 차이 없음(잡음 범위)인데 **하루 최악 손실(CVaR z −2.6/−2.0)·꼬리(라체프 −2.6)·자산곡선 곧음(K-비 −2.1/−3.0)** 에서 앱이 나음 → 샤프가 못 본 가치를 다른 기준이 확인.

**결론: 앱 그대로.** 어떤 기준으로도 후보가 앱을 확실히 이기지 못함. 3개월 실전 기록이 다음 판단 근거.
""")

with tab_info.expander("△ 새 판단 기준 G — 샤프 대신 '같은 위험에서 계좌가 얼마나 크나' (12-11)", expanded=False):
    st.markdown("""
**샤프는 믿을 만한가**: 큰 차이는 맞게 가림 (앱 부품 빼기는 샤프·G 모두 큰 손해). 작은 차이는 못 가림.
- 앱 샤프 2.13 자체의 오차가 큼 (10년 자료로 95% 범위 약 1.0~3.2).
- 위·아래 흔들림에 똑같이 벌점 · 계좌 성장과 낙폭을 직접 말하지 않음 · 많이 시험하면 우연히 좋아 보이는 것이 생김 · **노출을 늘린 것과 실력이 는 것을 구분 못 함**.

**성장 판정 G** (정상 블록 부트스트랩 Politis·Romano 1994, 낙폭 제약 성장 Grossman·Zhou 1993, 다중 시험 Holm 1979·Harvey·Liu 2015)
- **G1 같은 위험 성장**: 4시간 손익을 30일 덩어리로 섞어 3년 경로 2,000개 → 90% 경로에서 최대 낙폭 ≤ 40%가 되도록 배율을 맞춤 → 연수익 중앙·하위 10%. 앱 = 배율 3.23 · 중앙 +140% · 하위 10% +72%.
- **G2 우연 걸러내기**: 같은 배율(3.23)에서 앱보다 더 번 몫 → 변형과 앱의 포지션 차이를 날짜만 300번 밀어 만든 '가짜'와 비교 (크기·롱 쏠림·지속은 같고 시점만 깨짐) → 시험 18개 Holm 보정.
- **G4 추세·변동성 맞춤**: 추세장/횡보장 × 고/저변동 × BTC·ETH = 8칸, 앞(~2021)/뒤(2022~).
- **G5 해마다 고르게**: 같은 위험에서 해마다 성장 차이 · 가장 좋은 해(2017)를 빼고 G1 다시.
- 1판의 '앱보다 나은 경로 비율'·디플레이티드 샤프는 폐기: 순수 잡음으로 만든 가짜 변형도 0.91~0.975를 받음 (변형마다 맞춘 배율이 우연히 ±2% 흔들린 탓). 1판의 '유력 후보 3개'(급변 감지·FOMC 전 롱·바닥 확인 롱)도 취소.

**기준 검증 — 앱 부품을 빼면** (G1)

| 뺀 부품 | 연 중앙 | 비고 |
|---|---|---|
| 파동 국면 | +103% | 8칸 모두 손해 |
| 파동·흐름 정렬·추적 익절 셋 다 | +102% | |
| 흐름 정렬 | +130% | |
| 추적 부분익절 | +136% | |

**18개 재채점 — 같은 배율에서 가짜와 구분된 것은 셋, 모두 '확인된 추세에서 크게'**

| 방법 | 같은 배율 연 추가 | p (Holm) | 앞 / 뒤 |
|---|---|---|---|
| 스트리머 EMA가 같은 쪽이면 1.3배 | +15%p | 0.003 (0.06) | +21 / +9%p |
| 약한 신호 쉬기 (평균 크기 유지) | +13%p | 0.003 (0.06) | +12.5 / +13%p |
| 맞은 흐름 1.5배 (10일·2ATR 이상 수익) | +11%p | 0.003 (0.06) | +18 / +2.5%p |
| 바닥 확인 롱 · FOMC 전 롱 · 급변 감지 · 가치 구간 등 15개 | −1~+9%p | 0.17 이상 (Holm 0.45 이상) | 우연과 구분 안 됨 |

**하지만 같은 위험으로 맞추면 (G1·G5)**

| 방법 | G1 (배율) | 2017 빼면 앱 대비 | 이긴 해 | 2022~ 성장 차 (로그) |
|---|---|---|---|---|
| 앱 | +140% (3.23) | (+114%) | — | — |
| EMA 1.3배 | +150% (2.91) | −1%p | 7/11 | −0.03 |
| 약한 신호 쉬기 | +150% (3.00) | +2%p | 7/11 | +0.26 |
| 맞은 흐름 1.5배 | +148% (3.02) | −5%p | 5/11 | −0.14 |
| 셋 다 | +158% (2.48) | −2%p | 6/11 | −0.03 |
| 셋 다 · 약하게 (1.15·1.25배) | +157% (2.75) | +1%p | 7/11 | +0.14 |

- 셋을 합치면 같은 배율에서 연 +39%p지만 대부분 **노출을 늘린 몫** → 배율 3 그대로면 큰 낙폭 5개 평균 −29.7% → −35.8%.
- 같은 위험 이득 +17%p는 **거의 2017년 한 해** (로그 성장 +0.76, 나머지 10년 합 −0.02). 2023년 −0.23. 횡보장에서 손해 (ETH 횡보 −14~−19%p, BTC 횡보·저변동 −8%p).
- → **채택 안 함.** 가장 고른 '약한 신호 쉬기'(2017 빼도 +2%p, 2022~ +0.26)만 3개월 뒤 새 자료로 다시 볼 후보.
""")

with tab_info.expander("△ 과거는 반복되나 — 닮은 과거 국면·FOMC (12-11)", expanded=False):
    st.markdown("""
**방법** (Mulliner·Harvey 외 'Regimes', 2025 · 맨 그룹 그대로): 매달 12개월 변화 ÷ 10년 이동 표준편차(±3)로 상황을 숫자로 → 지금과 가장 닮은 과거 20% (최근 36개월 제외) → 그 달들 다음에 어땠나.
변수 기본 7(나스닥·장단기 금리차·유가·구리·단기 금리·변동성·주식채권 상관) + 확장 7(정책 불확실성=정치·물가·실업·산업생산·신용 스프레드·달러·통화량). FRED 1971~2026. 늦게 발표되는 자료는 1개월 늦춤.

| 1985~2026, 매달 그 시점 자료로만 | 다음 달 나스닥 롱/숏 샤프 | 방향 적중 |
|---|---|---|
| 그냥 보유 | 0.50 | (오른 달 61.6%) |
| 닮은 20% (기본 7) | 0.46 | 60.0% |
| 가장 다른 20% (대조) | 0.47 | 61.2% |
| 닮은 20% (확장 14) | 0.39 | 60.8% |
| 무작위로 고른 과거 달 200번 | 중앙 0.38 · 95% 0.51 | 기본 7이 이길 확률 22% |

- **닮은 과거로 시장 방향을 맞히지 못함** — 닮은 달이든 가장 다른 달이든 결과 같음. 논문의 샤프 0.82는 시장 방향이 아니라 팩터 6개 롱숏 묶음.
- 교차 검토: 신호가 94%의 달에 '롱'이라 0.46은 사실상 보유 효과. 시점 선택 정보만 재면 예측·실제 순위 상관 −0.09~+0.03 (고르는 비율 10·20·30%, 기간 1·3·12개월 모두) → **정보가 0에 가까움**. 미래 정보·정렬 오류 없음 확인.
- 변동성 예측: 지금 변동성만으로 설명력 0.50 → 닮은 과거 더해도 0.51.
- 코인 앱에 붙이기 (닮은 과거가 가리키는 쪽 ×1.25): 샤프 2.13→2.16, 2022~26 1.72→**1.65** · ×1.5면 2.08 → 채택 안 함. BTC를 직접 예측: 적중 55% = 오른 달 55%.
- **지금(2026-11)과 닮은 시기**: 유가·구리 급등, 변동성 상승, 주가 상승세 둔화 → 1987년 3~5월, 1990년 1~2월, 1996년 7~8월, 2010년 5~7월, 2011년, 2022년 1~3월.
  그 뒤 나스닥: 1개월 중앙 +1.2% · 3개월 +4.1% · 12개월 +11.7% (오른 비율 77%) / 2011년 뒤 닮은 달 뒤 BTC: 3개월 −1% · 12개월 +27% — **예측력 검증 안 됨, 상황 이해용**.

**FOMC(미국 금리 결정) 전후** (2016~2026 89번, 발표 = 한국 03~04시):
- 발표 12시간 전~발표 봉 수익이 평소의 4~5배 (+0.13~0.18%/4시간), 발표 봉 흔들림 1.34배 — 논문의 '발표 전 상승'이 코인에도 보임. 다만 연 8번 · t≈1로 우연과 구분 어려움.
- 규칙(발표 전 롱 +½ · 전후 절반 · 발표 뒤 숏 막기): 샤프 2.12~2.16, 2022~26 1.73~1.77 → 채택 안 함.
""")

with tab_info.expander("△ 실행 시간표·크기 곡선·시간대 (12-11)", expanded=False):
    st.markdown("""
**① 실제로 주문할 수 있는 마감만 실행하면** (앱 기록은 하루 6번 01·05·09·13·17·21시 KST 모두 실행 가정, 못 본 마감은 직전 포지션 유지)

| 실행하는 마감 | 샤프 | 배율 3 연 | 연도별 최대낙폭 평균 | 최대낙폭 |
|---|---|---|---|---|
| 6번 전부 (앱 기록) | 2.13 | +126% | −21.7% | −35% |
| **09·13·17·21 (새벽 2번 빼기)** | **2.15** | **+126%** | **−21.7%** | −43% (2022 하락장) |
| 8시간마다 01·09·17 | 2.12 | +127% | — | −34% |
| 09·21 / 13·21 | 2.09 / 2.11 | +122% / +121% | — | −43% / −41% |
| 09시 하루 1번 | 1.79 | +99% | — | −42% |

- **새벽 01·05시는 건너뛰어도 됨** — 샤프·해마다 낙폭 같음 (교차 검토: 6개 중 4개 시각 고르는 15가지 모두 샤프 1.99~2.17, 차이는 시각 운 범위).
- 주의: 최악 낙폭은 −35%→−43% (2022 하락장) — 15가지 중 가장 나쁜 값(나머지 −31~−40%). 같은 최악 낙폭을 원하면 배율을 2.3~2.5로 (연 약 +92%).
  원래 −35%도 확정치가 아니라 시각 운에 따라 ±6%p 흔들리는 값 중 하나.
- 하루 1번만 하면 손해(09시 1.79 · 05시 1.69 · 21시 2.09 — 시각 운도 큼) → 최소 하루 2번, 가능하면 09·13·17·21 네 번.
- 자기 전 거래소 예약 손절(밤 보호 1.5~4ATR): 1.5ATR만 2.22, 나머지 2.15 그대로, 2022~26은 1.77→1.74~1.76 → 숫자에 따라 오락가락해서 채택 안 함.

**② 신호 세기 → 크기 곡선** (지금 = 정비례)

| 곡선 | 샤프 (앞 ~2021 / 뒤 2022~) |
|---|---|
| **지금 정비례** | **2.13 (2.57 / 1.72)** |
| 약한 신호도 크게 (√) | 1.91 (2.40 / 1.47) |
| 강한 신호에 몰기 (1.5제곱 · 2제곱) | 2.09 · 2.03 (2.40·2.27 / 1.83·1.82) |
| 약한 신호(방향 세기 0.2 미만) 쉬기 | 2.15 (2.53 / 1.78) · 연도 낙폭 −21.7→−24.7% |

- 앞뒤가 엇갈리거나 차이가 작음 → 정비례 유지.

**③ 시간대·요일**: 앱 손익이 BTC·ETH·앞·뒤 네 칸 모두 같은 쪽인 칸은 05시 봉↑·21시 봉↓·목↑·일↓뿐 (13칸 중 우연으로도 1.6칸 기대).
일요일 절반 2.14 · 17~21시 봉 절반 2.00 (사고팔기 늘어 비용) → 채택 안 함.

- **정리**: 이번 세 방향 모두 앱 핵심을 넘지 못함. 지금 단계에서 수익을 가르는 건 ① 마감 확인 뒤 카드대로 실행 (하루 4번이면 충분) ② 3개월 실전 확인 뒤 최대 배율 6 ③ 입금액.
""")

with tab_info.expander("△ 흐름 전환 — 빨리 잡으면 더 버나 (12-07)", expanded=False):
    st.markdown("""
**앱 손익을 흐름 전환 기준으로 쪼갬** (2016~, 배율 1, BTC·ETH 합): 10일 넘게 간 흐름 **+828%** · 10일 안에 끝난 방향(가짜 전환) **−201%** (연 약 −10%) · 전환점→앱이 따라잡기까지(평균 8.5일) −68% (같은 손실의 다른 단면).
→ 가짜 전환 손실은 긴 흐름을 잡기 위한 '보험료'. 미리 구분할 수 있으면 좋지만, 아래 시험에서 구분되지 않았음.

| 시험 (기준 = 앱 그대로 샤프 2.13) | 따라잡기 | 가짜 뒤집힘/년 | 샤프 |
|---|---|---|---|
| 앱 그대로 | 8.5일 | 62 | 2.13 |
| ① 빠르게: 추세 3·7·14·30일 / 7·14·30일 | 6.2 / 7.6일 | 93 / 82 | 1.82 / 1.93 |
| ① 빠르게: 돌파 반대면 탈출 · 급변 감지 · 일찍 갈아타기 (8종) | 5.8~9.8일 | 55~66 | 1.79~2.14 |
| ② 작게 시작 (새 방향 1~6일 동안 키움 · 1ATR 전 ½ · 문턱) | 8.7~17.6일 | 11~57 | 2.02~2.11 |
| ③ 맞은 흐름(10~20일·2~3ATR)에 1.3~2배 | 8.5일 | 62 | 2.14~2.18 |
| ④ 완충 0.25 + 새 방향 1ATR 전 ½ | 12.1일 | 45 | 2.18 |

- **빠르게 할수록 나빠짐**: 따라잡기가 2~3일 빨라지는 이득보다 가짜 전환에 더 속는 손해가 큼. 지금 앱 속도가 균형점 근처.
- ④는 낙폭이 줄어 보였지만 교차 검토: **평균 노출이 13% 작아진 효과** — 같은 변동성으로 맞추면 연도별 낙폭·성장률 같음, 2022~26은 약간 손해, 30일 덩어리 섞기 500번에서 앞선 비율 58% (구분 안 됨).
- 50억 시뮬레이션: 전체 자료로는 노출을 맞춰도 20→27%였지만 **2022년 이후 자료만 쓰면 7→8% (중앙 1.78→1.67억)** — 2022년 한 구간 덕. 채택 안 함.
- **결론**: 흐름 전환은 지금 앱(평균 8.5일 뒤 따라잡기 + 추적 부분익절 + 파동 국면)으로 둠. 더 벌려면 방법보다 배율(낙폭 바닥 규칙)·입금액·실전에서 우위 유지가 결정적.
""")

with tab_info.expander("△ 바닥 예측 — 큰 롱 자리를 미리 잡을 수 있나 (12-07)", expanded=False):
    st.markdown("""
**큰 롱** = 그날 종가에 사서 90일 안에 −10%보다 +30%에 먼저 닿는 날. 일봉 BTC 2011~ · ETH 2016~. 개발 ~2021, **2022~26은 마지막에 한 번만 확인**.
매매 성적 = 직전 20일 최저 × 0.98 손절, +15% 가면 본전 손절, 최대 90일 (R = 손절폭 대비 수익 배수).

| 신호 | 큰 롱 적중 (개발 / 2022~26) | 평균 R (개발) | 바닥 뒤 |
|---|---|---|---|
| 폭락장(1년 고점 −40%) 아무 날 | 36% / 29% | +2.1 | |
| 같은 국면(MVRV<1·200일선 아래) 아무 날 | BTC 50%·ETH 35% / 38%·36% | +2.8·+1.6 | |
| 깊은 바닥 진입 · 투매일 · RSI 과매도 (미리 찍기) | **0~25%** | | 0~4일 전 |
| 스트리머 EMA 7/25 골든크로스 | 37~42% | | 10~15일 |
| 앱이 롱으로 돌아선 날 | 38% / 25~33% | +0.7~0.9 | 8일 |
| **V1: 높은 저점 + 25일선 회복 (MVRV<1·200일선 아래)** | **57% / BTC 50%·ETH 43%** | **+5.0~5.9** | 12~30일 |

- **바닥을 미리 찍는 건 안 됨 (가장 단단한 결론)**: 미리 찍는 신호 약 12/52 = 23% vs 36% (p≈0.03), 진입 뒤 30일 추가 하락 중앙 −15~−23% → 손절에 먼저 걸림 (레버리지면 더 치명적).
- **교차 검토(순열 1000번)로 깎인 것**: V1이 '같은 국면 아무 날'보다 낫다는 근거는 없음 — 남겨둔 구간 5/11 vs 36% (p≈0.34), 코인별 p≈0.5. 평균 R도 극단값 하나(ETH 2016-12 +31.6R)가 좌우.
  신호 약 45가지를 시험한 것을 감안하면 개발 구간 57%/57%는 우연으로도 나올 수 있는 수준. '높은 저점' 조건의 추가 가치도 확인 안 됨.
- **정직한 결론**: 정보는 '언제'가 아니라 **'국면'(MVRV<1·200일선 아래)**에 있음. 이 국면의 아무 날도 90일 안 큰 롱 36~50%. 그 안에서 정확한 날을 고르는 방법은 검증되지 않음.
  확인형(25일선 회복)은 '미리 찍기'의 손절 함정을 피하는 정도 — 바닥보다 12~30일 늦음. 앱도 바닥 뒤 평균 8일쯤 롱으로 돌아섬.
- **앱에 덧대기** (설정 '바닥 확인 롱', 기본 꺼짐): 샤프 2.13→2.20, 배율 3 연 +126→+143% — 설계를 전체 기간을 보며 골라 2022~26(1.71→1.74)도 깨끗한 확인이 아님. 엄격 기준 미달.
- 지금처럼 V1이 뜨려면 '높은 저점' 때문에 가장 빨라도 12-25, 그리고 반등이 필요 (BTC는 25일선 위·실현가 아래라는 좁은 가격대).
""")

with tab_info.expander("△ 상황별 방법 고르기 — 차트 파악 뒤 골라 쓰면 더 버나 (12-07)", expanded=False):
    st.markdown("""
**방법 10개** (앱 기본 · 스트리머 EMA ½/끔/1.3배/단독 · 가치 보정 · 깊은 바닥 숏 끔 · 실현가 아래 숏 ½ · 과열 롱 ½ · MVRV 단독)
× **상황** (일봉 EMA 추세 · 변동성 · MVRV · 1년 고점 대비 낙폭과 그 조합). 2018-07~2026-12, 전환 수수료 포함, 기준 = 앱 그대로 샤프 1.92.

| 상황 나누기 | 지나고 보니 최고 (실전 불가) | 그때까지 자료로 고르기 (실전) | 앞 5년 1등이 뒤 5년에도 좋음 |
|---|---|---|---|
| 추세 (상승·하락·혼조) | 2.01 | **2.01** | 5/6 |
| 추세 × 변동성 | 2.19 | 1.96~2.06 (설정 따라 통과·기각) | 7/12 |
| 추세 × MVRV | 2.10 | 1.81 | 7/11 |
| 추세 × 변동성 × MVRV | **2.29** | **1.91** | 7/13 (동전 던지기) |
| 최근 90일 잘한 방법 따라가기 | | 1.60 (최악) | |
| 방법 10개 평균 섞기 | | 1.97 (낙폭 −12→−9%, 수익 31→24%) | |

- **잘게 나눌수록 '지나고 보니'는 좋아지고 실전은 나빠짐** — 칸마다 표본이 적어 우연히 좋았던 방법을 고르게 됨.
- **이어지는 것은 하나**: 뚜렷한 상승추세(일봉 EMA 묶음 ≥ 3)에서 앱과 같은 방향이면 크기 키우기 (두 코인·앞뒤 모두). 그래도 전체 +0.09 → 엄격 기준 미달, 관찰.
- 앱은 이미 엄격 기준을 통과한 '상황별 조절'만 씀: 흐름 정렬(주·일·4H), 파동 국면 2배/¼ (12-14 강화, 전엔 1.5배/½), 추적 부분익절, 돈의 흐름.
- 사람이 하기 쉬운 '최근에 잘 맞던 방법으로 갈아타기'가 가장 손해 (1.92 → 1.60, 최근 1년 −0.10).
""")

with tab_info.expander("△ 가치 구간 — '실현가·CVDD 아래 = 바닥' 검증과 방향 정확도 (12-07)", expanded=False):
    st.markdown("""
**질문**: 실현가(모든 코인의 평균 매입가)·CVDD(장기 보유자 기준 바닥선) 아래면 사도 되나? 레버리지면 죽나? 앱 방향을 더 맞힐 수 있나?
MVRV = 가격 ÷ 실현가 (코인메트릭스 실측, BTC 2011~ · ETH 2016~). CVDD는 지금 실현가의 약 0.98배라 'MVRV 0.8 아래'가 과거 CVDD 바닥 깊이에 가까움.

| 그날 샀다면 | 사건 | 그 뒤 더 빠짐 (중앙 · 최악) | 90일 뒤 플러스 | 1년 뒤 플러스 (중앙) |
|---|---|---|---|---|
| 실현가 처음 깬 날 | 14 | −33% · −80% | 36% | 50% (+4%) |
| MVRV 0.8 처음 아래 | 8 | −19% · −72% | 75% | 88% (+88%) |

- **스트리머 말이 맞음**: 장기로는 사는 구간이지만 산 뒤에도 평균 20~30% 더 빠짐 → 레버리지 롱은 청산 위험 (버틴 레버리지 중앙 2~5배, 최악 1.3배). 단 깊은 바닥 사건은 8개뿐 (1년 뒤 플러스 7/8, 신뢰구간 약 53~98%).
- **앱 방향 적중률**: 다음 4시간 50.5% · 1주 53% · 1달 53~55%. 앱은 '자주 맞히기'가 아니라 '맞을 때 크게'로 법 → 적중률만 올리는 필터는 손해.
  스트리머 차트 세팅(EMA 7·25·50·200, VWMA 100) 반대면 쉬기: 적중률 52.7→54.0% ↑ · 샤프 2.13→1.94 ↓ (기각). 일봉 EMA200 필터 1.92, VWMA100 1.87 (기각).
- **구간별 앱 숏**: 깊은 바닥(<0.8) BTC −1.0%/년 · ETH +0.3%/년. 실현가 바로 아래(0.8~1)는 +1.7 · +4.2%/년 → 폭락이 이어지는 구간이라 '실현가 아래면 숏 끔'은 손해 (샤프 2.09).
- **보정 시험 (설정, 기본 꺼짐)**: MVRV 0.95→0.65 사이에서 숏을 1→0, 그만큼 작은 롱(앱 보통 크기 ¼). 샤프 2.13→2.19, 모든 조각 나빠지지 않음 · 배율 3 연 +126→+125%, 낙폭 −35→−34%.
- **교차 검토로 깎인 것**: 개선 대부분이 구간에 떨어진 뒤 1~3일 반등에서 나옴. 반영이 하루 늦으면 +0.04, 0.8 계단형은 +0.106→+0.015로 무너짐. 가장 좋은 날 10일을 빼면 거의 0.
  가격 ÷ 아주 느린 평균으로도 같은 효과 → 온체인만의 정보는 입증 안 됨. **방향을 더 맞히는 게 아니라 흔들림만 조금 줄임** → 엄격 기준 미달, 표시만.
- **손해 보는 경우**: ETH 2018~19 같은 긴 하락장 (배율 3 기준 2018 −17%p · 2019 −37%p). 이득은 2020·2022·2025·2026 같은 V자 바닥.
- **결론**: 바닥 구간은 '현물로 천천히 모으는 자리'(레버리지 없이)로는 근거가 있지만, 4시간 선물 방향을 더 맞히는 재료는 아님. 선물은 앱 신호 + 낙폭 바닥 배율 그대로.
""")

with tab_info.expander("△ 최적 배율 — 낙폭 바닥 규칙 (12-04)", expanded=False):
    st.markdown("""
**조건**: 80 USDT 시작 · 매달 10만원 · 2032년 말 50억. 앱 11년 4시간 손익(코인베이스 BTC·ETH)을 30일 덩어리로 섞어 3,000번, 3년에 한 번 한 봉 급락(BTC −25%·ETH −30%) 넣고 청산까지 반영.
낙폭은 입금을 뺀 '좌당 가치'로 잼 (교차 검토 반영). **그대로** = 검증 성적이 실전에서도 그대로 · **절반** = 수익이 절반만.

| 규칙 | 50억 확률 (그대로) | 2032 중앙 | 중간 낙폭 그대로 → 절반 | −50% 넘는 경우 (절반) | 청산 |
|---|---|---|---|---|---|
| 고정 3 | 0% | 2.0억 | −34% → −50% | 49% | 0% |
| 고정 4 | 6% | 6.3억 | −43% → −61% | 86% | 1% |
| **낙폭 바닥 최대 6 · 한계 50%** | **20%** | **8.2억** | **−46% → −49%** | **5%** | 3% |
| 고정 6 + 브레이크 (−35%면 3) | 31% | 16.3억 | −49% → −61% | 94% | 3% |
| 고정 5 | 29% | 18.4억 | −51% → −71% | 98% | 3% |
| 고정 8 | 76% | 249억 | −72% → −90% | 100% | 11% |

- **결정**: 청산 3% 이하 + 수익이 절반이어도 중간 낙폭 60% 안 → 이 둘을 지키는 것 중 50억 확률이 가장 높은 '낙폭 바닥 최대 6 · 한계 50%'.
- 배율 = 최대 × (지금 − 고점의 절반) ÷ 지금의 절반 → 고점 6 · −10% 5.3 · −20% 4.5 · −30% 3.4 · −40% 2.0 · −50% 0.
- 수익이 절반이면 어떤 규칙도 50억 0~6% — 목표는 '실전에서 우위가 남느냐'와 입금액에 달림. 매달 30만·50만이면 (브레이크 규칙 기준) 17% → 34% → 46%.
- 롱·숏 따로 배율: 2016~21에서 정한 비율을 2022~26에 그대로 쓰면 같은 위험에서 손해 → 같은 배율.
- 명목 상한(두 코인 합 자본 5배)은 확률을 조금만 깎음(20%→18%). 배율 2 넘으면 거래소 교차 증거금·레버리지 10배.
- 순서: 최대 3으로 2~3달 실전 확인 → 실제 손익이 앱 기록의 70% 이상이면 최대 6.
""")
with tab_info.expander("△ 두 갈래 — 설명 모델(가격이 왜 여기인가) vs 수익 모델(돈 버는 변수) (12-01)", expanded=False):
    st.markdown("""
**① 설명 모델 — 매매 신호 아님, 상황 이해·시나리오용** (코인베이스 BTC·ETH, 12-01 기준)

| 무엇 | BTC | ETH |
|---|---|---|
| 장기 적정가 (세계 중앙은행 자산 × 희소성 / 활성 주소, 월 R² 0.90 · 0.77) | **98,200** · 지금 59,500 → **−39%** (과거 하위 16%) | **1,395** · 지금 1,663 → **+19%** |
| 최근 1년 하락 분해 (로그) | −0.42 = 유동성 −0.08 · 희소성 +0.05 · **설명 안 됨 −0.39** | −0.59 = 유동성 −0.19 · 활성주소 +0.17 · **설명 안 됨 −0.57** |
| 하루 움직임 설명력 (표본 밖 R², ETF 전→후) | 0.29 → **0.35** | 0.27 → 0.34 |
| 고점 이후 분해 (로그) | 124,720(10-06) → 59,539: −0.74 = 나스닥 −0.07 · 테이커 +0.04 · 기타 ±0.03 · **설명 안 됨 −0.69** | 4,831(8-22) → 1,663: −1.07 = 나스닥 −0.10 · 테이커 −0.12 · **설명 안 됨 −0.85** |
| 하루 충격 민감도 (최근 1년) | 나스닥 −3% → −1.5% · VIX +5 → −0.8% · 테이커 매도 쏠림 −2σ → −1.6% · 코인베이스 프리미엄 −2σ → −1.1% | −2.3% · −1.4% · −2.2% · −1.2% |
- 하루 움직임의 1/3은 같은 날 요인으로 설명됨(가장 큰 것: 테이커 순매수 놀람 β +0.40, ETF 뒤 생긴 코인베이스 프리미엄 +0.25, 나스닥 +0.14). 하지만 이번 하락은 거시·유동성으로 거의 설명 안 됨 → 코인 안쪽(레버리지 정리·심리)의 느린 흐름 = 추세가 잡는 부분.

**② 수익 모델 — 다음 움직임을 맞히고 수수료를 넘는 것만**
| 변수 | 다음 7일 (앱 통제) | 세 구간 판정 | 쓰임 |
|---|---|---|---|
| 추세 7~90일 + 호흡 | IC +0.09 · 30일 +0.19 | 기준 | 방향·크기 |
| 미국 현물 수요 (코인베이스·테더 프리미엄) | +0.05 (ETF 후 +0.08) | 채택 | 돈의 흐름 주머니 |
| 카일 λ 높을 때 크기 ½ | 위험 | 비트겟 p 0.005 · 바이낸스 p 0.06 | 지켜볼 후보 |
| 설명 모델에서 온 것: 적정가 괴리 · 설명 안 된 7일(되돌림) · 설명된 7일 | −0.10 · −0.04 · −0.06 | 구간마다 뒤집힘 → 기각 | — |

**③ 다리 시험**: '설명 안 된 움직임은 되돌아가고 설명된 움직임은 이어진다'를 시험 → 둘 다 약하게 되돌아갈 뿐 차이 없음(−0.04 vs −0.06), 바이낸스에서만 통과·비트겟 2.27→2.17 → 기각. 설명 모델과 수익 모델은 따로 써야 함.
**쓰는 법**: 진입·익절·손절 = 수익 모델(카드). 설명 모델 = '왜 빠졌나·얼마나 싸 보이나·나스닥이 크게 빠지면 얼마쯤 흔들리나' 같은 맥락과 위험 크기 짐작용.
""")
with tab_info.expander("△ 경제 이론 → 가격을 설명하는 변수 vs 돈 버는 변수 (12-01)", expanded=False):
    st.markdown("""
코인베이스 BTC·ETH 하루 단위 2015-08~2026-11. **설명력** = 같은 기간 가격 변화와의 순위 상관(또는 수준 R²) · **예측** = 다음 7일 수익과의 순위 상관, 앱 포지션·지난 7일 수익을 뺀 몫(수요일 표본) · **돈** = 앱에 더해 세 구간(코인베이스 2015~22 · 바이낸스 2018~22 · 비트겟 2022-08~) 엄격 판정.

| 이론 | 변수 | 설명력 | 예측 (ETF 전→후) | 돈 |
|---|---|---|---|---|
| 자기강화 순환·민스키 | **추세 7~90일** | — | **IC +0.09 · 30일 +0.19** | **앱 핵심** |
| 정보비대칭·카일 | **미국 현물 수요 (코인베이스·테더 프리미엄)** | +0.07 | **+0.05 (+0.04→+0.08)** | **돈의 흐름 (채택)** |
| 시장미시구조 | 테이커 순매수 | **같은 날 +0.49** | +0.03 (−0.02→+0.13) | 주머니 기각 |
| 기관 수요 | ETF 순유입 | **같은 날 +0.41** (전날 수익→유입 +0.38) | 다음 날 +0.05 · 7일 −0.02 | 가격을 따라감 |
| 화폐수량설·화폐수요(쉴링-울리히) | M2 · 세계 중앙은행 자산 · 희소성 닻 | **수준 R² 0.84 · 0.65 · 닻 0.89** | 닻 괴리 −0.10 (싸면 오름, −0.11→−0.10) | 2.30→2.22 · 1.85→1.75 · 2.27→2.33 기각 |
| 네트워크 경제학(메칼프) | 활성 주소 · 해시레이트 | 20일 +0.27 · 수준 R² 0.92(해시) | +0.03 | — |
| 경기순환·국제금융 | 나스닥 · 달러 · 실질금리 · 하이일드 | +0.24 · −0.13 · −0.05 · 20일 −0.42 | −0.08(−0.11→−0.01) · +0.06 · −0.08 · −0.14(2023~) | 모두 기각 |
| 유동성 선호 | 연준 순유동성 20일 | +0.12 | +0.07 (+0.11→**−0.06** 뒤집힘) | 기각 |
| 보유비용·무기한 선물(AHJ) | 펀딩 · 베이시스 | +0.01 · +0.03 | 0.00 | 캐리만 연 +1.4% |
| 유동성 나선(브루너마이어-페데르센) | 비유동성 × 방향 | — | +0.02 (−0.02→+0.09) | 기각 |
| 카일 λ (가격 충격) | λ z>1이면 크기 ½ | — | 다음 앱 손익 −0.07 | 비트겟 **+0.14** (같은 날짜 이동 가짜 200번 중 1번만 넘음, p 0.005) · 바이낸스 +0.09 (p 0.06) · 변수 40개 중 골라낸 것 → **지켜볼 후보** (실시간 테이커 자료 없음) |
| 호크스 자기흥분 · 임계현상(LPPLS) · 복잡계 연쇄(흡수비) · 마르코프 | 내생 비율 · 거품 신뢰도 · 흡수비 변화 · 국면 기대수익 | — | +0.03 · −0.03 · +0.03 · +0.02 | 기각 |
| 극단값 이론 | 하락 꼬리 배수 (2년 창) | — | +0.12 (큰 하락 뒤 회복 3번이 대부분) | 2.30→2.30 · 1.85→1.77 · 2.27→2.18 기각 |
| 전망이론 · 칼만 · 온체인 | 처분 효과 · 칼만 추세 · 거래소 순입금 | — | 없음 · +0.16 샤프 · −0.08 | 기각 · 기각 · 선택 주머니 |

**왜 갈리나**: 설명 변수는 가격과 **같이** 움직이거나(테이커 +0.49 · ETF +0.41 · 나스닥 +0.24) 긴 수준을 맞춤(M2 R² 0.84). 이미 가격에 들어간 정보라 쉴링-울리히 결론대로 다음은 거의 마팅게일.
돈 버는 변수는 **천천히 퍼지는 정보**뿐: 레버리지·심리가 스스로 키우는 추세(자기강화·민스키), 정보 가진 미국 현물 매수가 가격보다 먼저 드러나는 프리미엄(카일). 느린 닻(화폐수요·극단값)은 IC는 커도 독립된 사이클이 3~4번뿐이라 세 구간을 못 넘음.
위험 변수(유동성·호크스·카일 λ)는 방향이 아니라 '얼마나 흔들릴지'를 맞힘.
자료가 늦게 시작한 변수(하이일드 2023-11~, 펀딩·베이시스 2020~, 화폐수요 닻 2019-07~)도 모두 갖춰진 비트겟 2022-08~ 구간에서 하나도 기본(2.27)을 0.10 넘게 못 올림. 교차 검토: 앞날 정보 누출 없음.
""")
with tab_info.expander("△ 마감 확인 vs 접속 즉시 실행 (11-26)", expanded=False):
    st.markdown("""
코인베이스 BTC·ETH 1시간 봉 11년, 앱 핵심(추세+호흡·변동성 상한·완충)+추적 부분익절을 '봉 중간에 지금 가격으로 마감했다면'으로 정확히 재계산 (마감 실행 0.03%, 봉 중간 0.06%).

| 실행 방식 | 연 수익 (배율 1) | 샤프 | ETF 후 샤프 | 최대 낙폭 |
|---|---|---|---|---|
| **4H 마감 확인 뒤 (지금)** | **+31%** | **1.94** | **1.68** | −16% |
| 매시간 지금 가격으로 즉시 | +27% | 1.77 | 1.28 | −12% |
| 4H마다 한 번 접속해 즉시 | +29% | 1.84 | 1.30 | −15% |
| 줄이기·손절만 즉시 | +26% | 1.81 | 1.42 | −12% |
| 부분익절만 즉시 | +28% | 1.90 | 1.63 | −16% |
- 수수료를 같게 해도 즉시 실행은 수익 −1.4%p, ETF 후 샤프 1.68→1.54. 봉 중간 돌파의 상당수가 마감 전에 되돌아와서 사고팔기만 늘어남(거래 535→1,003번/년).
- 그래서 카드의 '지금 가격이면 …마감에'는 미리보기만, 실행은 마감 확인 뒤.
""")
with tab_info.expander("△ 구조 지도 — 엘리어트·지지저항·추세선·피보를 '가짜 레벨'과 겨루기 (11-26)", expanded=False):
    st.markdown("""
**재는 법**: 레벨 22종이 알려진 뒤 가격이 1.5ATR 떨어져 있다가 닿으면 → 1.5ATR 먼저 되튀면 '버팀', 반대로 1.5ATR 먼저 가면 '뚫림'.
**가짜 레벨**(같은 레벨을 ±1.5~4ATR 옮김)과 비교하되, 직전 4H 파동 안의 **같은 위치**에 있는 가짜끼리 맞춰 비교 (교차 검토 반영 — 위치를 안 맞추면 효과가 약 2배 부풀려짐).
코인베이스 BTC·ETH 1시간 11년(닿음 2.3만 번) · 알트 12개 4시간 5년(6만 번) · 가짜 시장 40개(하루 순서 섞기 20 · 하루 부호 뒤집기 20).

**① 위치가 거의 다 정함** (직전 확정 4H 파동 A→B, 레벨 종류와 상관없이)
| 닿은 자리 | 버팀 (BTC·ETH) | 알트 | 뜻 |
|---|---|---|---|
| 30~70% 되돌림 (받침 구역) | 53% | 54~55% | 가짜 시장 51~52% → 살짝 버팀 (+2%p) |
| 90% 넘게 되돌림 · 시작점 A | **42% = 58% 뚫림** (앱 반대 방향 레벨 60%, ETF 후 55%) | 53% 뚫림 | 엘리어트 무효화선 근처는 아무 가격이나 잘 뚫림 |
| 되돌림 뒤 끝 B 재시험 | 46% | 47% | 신고점·신저점 쪽 |
- 시작점 − 받침 구역 버팀 차이: 실제 −11.8%p (BTC −10.0 · ETH −13.6) vs 가짜 시장 40개 −5.4 ~ +5.7%p → 우연 아님. 다만 '깊게 되돌리면 그 방향 계속'이라는 짧은 모멘텀과 같은 것.

**② 같은 위치에서 레벨 종류가 더하는 몫** (진짜 − 같은 위치 가짜, 90% 구간)
| 레벨 | BTC·ETH | 알트 12개 | 판정 |
|---|---|---|---|
| 전주 고가·저가 | −3.7%p (−5.4 ~ −1.6) | −1.5%p | 더 뚫림 (확실) |
| 4H 꼭짓점 ×3 · ×6 | −1.7 · −2.3%p | −0.9 · −1.9%p | 조금 더 뚫림 |
| 같은 고점·저점 두 번 | −2.9%p (−6.5 ~ +0.4) | −3.9%p | 더 뚫리는 쪽 (BTC·ETH는 확실하지 않음) |
| 짧은 추세선 · 전월 고저 · 라운드 | −2~−4%p | −1~−3%p | 조금 더 뚫림 |
| 피보 0.618 | +0.7%p (−1.3 ~ +2.4) | −1.9%p | **특별하지 않음** (그냥 쟀을 땐 +6.3%p였지만 위치 효과) |
| AVWAP · 50/200일선 · 매물대 · 피보 확장 · 큰 추세선 | ±3%p 안, 코인·괄호마다 부호 바뀜 | | 무작위와 같음 |

**③ 앱에 더하면** (코인베이스 2015~22 · 바이낸스 2018~22 · 비트겟 2022-08~ 엄격 판정)
| 시도 | 결과 | 판정 |
|---|---|---|
| 시작점 이탈 쪽 주머니 ×¼ | 2.30→2.44 · 1.85→2.09 · **2.27→2.13** (앱 추세 통제 뒤 IC 0) | 기각 |
| 안쪽 되돌림 쪽 · 둘 다 · 전주 고저 돌파 (×¼·×½) | 비트겟 2.27→1.45~2.06 | 기각 |
| 받침 구역 지정가(0.5·0.618·0.7, 24시간) vs 마감가 | 신호당 −0.13~−0.17% (90% 구간 0 아래, 수수료 빼고도). 체결된 때의 시장가 성적 −0.2~−3.1% vs 안 체결 +2.1~+2.6% (역선택). ETF 후만 +0.1% | 기각 |
| 시작점 손절 (7일 보유) | +0.10% (90% −0.10~+0.30%), ETF 후 −0.23% | 불확실 |

**쓰는 법**: 방향은 앱. 카드 칩 '구조'와 전환 가격표 펼침의 구조 지도·차트(주황 점선 = 방아쇠, 초록 띠 = 받침 구역)로 어디서 뚫리기 쉬운지만 봄.
시작점·전주 고저처럼 뚫리기 쉬운 곳에서 '지지받겠지' 반대 매매는 불리. 앱 쪽 방아쇠가 뚫리면 앱 방향이 맞아 가는 자리, 앱 반대 쪽 방아쇠가 뚫리면 앱 전환이 가까운 자리. 앱 진입은 그대로 마감가.
""")
with tab_info.expander("△ 없는 자료 만들기 2차 — 호가 깊이·청산 지도·대중 관심 (11-25)", expanded=False):
    st.markdown("""
| 직접 만든 자료 | 검증 결과 | 판정 |
|---|---|---|
| **과거 호가 깊이** (바이낸스 선물 30초 기록 2023-01~, ±1·2·5% 매수벽·매도벽) | 벽 크기 자체는 효과 없음. '1주 동안 ±5% 매수벽이 매도벽보다 빨리 늘면 다음 1주 오름'이 ETF 후 부분 상관 +0.09(p 0.00), 앱에 ¼ 얹으면 ETF 후 샤프 2.05→2.29 | **관찰 후보**: 2023년엔 반대(−0.12~−1.03), 하루만 늦게 알아도(공개 파일 지연) ETF 후 +0.10·2023~ −0.07, 2026년 BTC 효과 0, 54개 시험 중 하나 → 안 넣음 |
| **청산 지도 계산** (미결제 증가 → 레버리지 10~100배 청산가 쌓기, 가격 지나가면 삭제) | '가격은 청산 물량 많은 쪽으로 끌려간다' 반대: 1일 −0.03(p 0.02), 1주·3주 0 | 효과 없음 |
| **대중 관심** (위키백과 비트코인·이더리움 조회수 2015~, 한국어·'암호화폐' 포함) | 1년 평균 대비 관심 높으면 3주 뒤 +0.10 — 그러나 2020~23만 +0.27, 2016~19 −0.31, 앱에 얹으면 −0.11~−0.43 | 시대마다 뒤집힘 → 안 씀 |

- 1차(옵션 공포 지도·펀딩 수익)와 합쳐 직접 만든 자료 6종 모두 앱의 돈의 흐름 점수를 넘지 못함. 호가 깊이는 실시간 기록을 직접 쌓아 앞으로 다시 검증할 가치가 있는 유일한 후보.
""")
with tab_info.expander("△ 없는 자료 만들기 — 옵션 공포 지도 복원·펀딩 수익 (11-25)", expanded=False):
    st.markdown("""
**① 옵션 공포 지도 (유료 자료를 직접 복원)**: 데리빗 옵션 체결 기록(2019-04~2026-11, 날마다 08~12시 UTC 표본, BTC 하루 평균 1,800건)에서
ATM 내재변동성 · 풋 스큐(하락 보험료) · 스큐 변화 · 기간 구조 · 풋/콜 거래 비 · 풋·콜 매수 비중 · 변동성 프리미엄 8가지를 날마다 계산.
- 다음 1주·3주 수익과 순위상관 −0.04 ~ +0.06, 과거 수익·앱 흐름 점수를 빼면 −0.03 ~ +0.05, 시간 어긋낸 우주 p 0.05~0.98 → **예측력 없음**.
- 하락 보험료가 비쌀 때(공포) 반등한다는 통념도, 비쌀 때 더 빠진다는 반대도 확인되지 않음.

**② 방향과 무관한 두 번째 수익 (현물 매수 + 무기한 매도로 펀딩비 받기)**: 실제 펀딩 기록 2020~2026.
- 자기 자본 대비 연 2020~21 +12~25% → ETF 후 +4.8% → 2025 +3.4% → 2026 +1.4% (BTC 펀딩 연 15% → 3%로 줄어듦).
- 앱과 상관 0. 놀리는 증거금 절반에 얹으면 2020~ 연 +46.9% → +52.9%, 낙폭 16.2% → 15.5% — 그러나 **요즘은 연 +1.5%p 안팎**이고 거래소 하나에 모든 돈이 묶이는 위험(FTX형)이 큼 → 앱에 넣지 않음.
""")
with tab_info.expander("△ 새 방향 네 가지 — 선후 관계·충격·청산·분산·머신러닝 (11-24)", expanded=False):
    st.markdown("""
| 시험 | 결과 | 판정 |
|---|---|---|
| **BTC→ETH 선후 관계** (1시간 봉) | ETF 전 BTC 4시간 움직임 뒤 ETH 반대로 −0.04 → ETF 후 따라가기 +0.03 | 시대마다 부호가 뒤집힘 → 안 씀 |
| **충격 되돌림** (1시간 3~6σ 급변 뒤) | ETF 전 4시간 안 되돌림(ETH 6σ −0.61σ) → **ETF 후 같은 방향 이어짐**(ETH 4σ 뒤 12시간 +0.24σ) | 시장 성격 변화 확인. 1시간 안 반응이 필요하고 부호가 바뀌어 안 씀 |
| **빠져나오는 법 5가지** (2단 정리·다시 채우기·뻗을 때 덜기·시간 손절·넓은 추적) | 모두 지금 추적 절반(2ATR)보다 같거나 나쁨 (2017~ 샤프 2.12 → 1.92~2.11) | 지금 유지 |
| **같은 엔진, 전통 시장** (나스닥100·유로·엔화·금, 비트겟 상품 있음) | 코인 앱과 상관 +0.03이지만 전통 쪽 샤프 2017~ +0.17·ETF 후 −0.14 → 섞으면 1.82 → 1.68~1.39 | 안 씀 |
| **머신러닝 통합** (재료 49개, 그레이디언트 부스팅·릿지, 6개월마다 걷기 검증) | 시험 상관 2020~23 −0.11·−0.07, ETF 후 +0.05·+0.08 — 앱 흐름 점수(+0.14, 겹침 없이 +0.18)보다 낮고 흐름·추세를 빼면 0 | 안 씀 (학습 R² 0.39 = 과적합) |

- 이번 시험에서도 가장 강한 것은 앱이 이미 쓰는 **돈의 흐름 점수**(ETF 후 유일하게 우연 범위를 넘음).
""")
with tab_info.expander("△ 변동성으로 좋은 자리 잡기 — 예측 엔진·눌림 진입·수축 경계 (11-24)", expanded=False):
    st.markdown("""
**① 변동성 예측 엔진 (HAR: 1시간 실현변동성 1봉·1일·1주·1달 + 하락 쪽 변동성, 90일마다 다시 맞춤)**
- 다음 7일 변동성 예측 오차(QLIKE)가 지금 방식보다 BTC ETF 전 0.56→0.35, ETF 후 0.22→0.19 — **더 정확함**.
- 그러나 그 예측으로 크기를 정하면 샤프 2017~ 1.99 → 1.91 (ETF 전 −0.19, 후 +0.13) → 채택 안 함. 지금 방식도 급등락 때 크기를 줄이는 역할은 충분히 함.

**② 변동성 맞춤 눌림 진입** (앱이 수량 변경을 말하면 마감가 − k×4시간 변동성에 지정가, M시간 뒤 못 닿으면 시장가 · 1시간 봉 체결 시뮬레이션)

| | 비트겟 2022-08~ | 코인베이스 2017-07~ |
|---|---|---|
| **마감 직후 지정가(0.02%)** | **샤프 2.14 · 연 +40%** | **2.04 · +30%** |
| 마감 직후 시장가(0.06%) | 1.93 · +36% | 1.84 · +27% |
| 늘릴 때 눌림 기다림 (k 0.25~1, 2~8시간) | 1.81~2.12 · 연 −1~−8%p | 1.69~2.04 · −0.4~−6%p |
| 줄일 때 반등 기다림 | 2.06~2.13 · −1~+1%p | 2.02~2.07 · 0~+1.4%p |

- **눌림을 기다리면 손해**: 앱 신호는 추세라 대개 바로 그 방향으로 가고, 지정가가 체결되는 건 신호가 틀릴 때뿐(평균 체결가가 마감가보다 오히려 나쁨).
- **진짜 차이는 주문 방식**: 마감 직후 지정가(Post-only, 매수1·매도1호가)와 시장가의 차이가 연 3~4%p, 샤프 0.2. 지정가가 30분 안에 안 되면 그때 시장가.

**③ 수축 경계** (변동성이 1년 중 하위 10%면 크기 상한을 중앙 변동성 기준으로 묶음): 샤프 1.99 → 1.86 → 채택 안 함.
""")
with tab_info.expander("△ 변화를 따라가는 분석법 — 적응형 16가지 검증 (11-19)", expanded=False):
    st.markdown("""
ETF 뒤 변동성 축소·BTC 우위 같은 구조 변화를 분석법이 스스로 따라가게 만드는 방법들 (코인베이스 BTC 2015~·ETH 2016~, 모두 그 시점까지 자료만).

| 방법 | ETF 전 2017~24.1 | ETF 후 24.1~ |
|---|---|---|
| **지금 고정 설정** | **2.24** | **1.82** |
| 최근 성적 좋은 추세 속도에 무게 (반감기 90·180·365일) | 1.84~2.12 | 1.47~1.87 |
| 롱·숏 중 최근 잘 맞는 쪽 크게 | 2.17~2.23 | 1.75~1.82 (낙폭 −12%) |
| 추세장·되돌림장 감지해 크기 조절 | 2.04 | 1.62 |
| ETH/BTC 추세로 BTC·ETH 비중 기울이기 | 2.24~2.25 | 1.72~1.77 |
| BTC 롱·ETH 숏 짝 주머니 | 2.38~2.42 | 1.74~1.80 |
| 6개월마다 최근 1·2년 1등 설정으로 갈아타기 (2019~) | 1.94~1.99 | **1.49~1.72** |
| 설정 16개 섞어 쓰기 (2019~) | 1.90 | 1.84 |

- **배우는 방식은 모두 지금보다 나쁨.** 2년 성적으로 본 샤프의 오차(±0.9)가 설정 사이 차이(0.3)보다 3배 커서, '최근 1등'은 대부분 운 → 갈아탈 때마다 늦게 따라가고 손해.
- **앱은 이미 변화를 따라가고 있음** (추정 없이 구조로):
  - 변동성 목표 크기: BTC 크기 상한 평균 0.81 → 0.98 (+21%), 평균 포지션 0.22 → 0.27 — 출렁임이 줄어든 만큼 자동으로 크게 듦.
  - 코인별 따로 방향: ETF 뒤 BTC 숏 비율 39% → 47%, ETH 39% → 52%, BTC 롱·ETH 숏 동시 14% — BTC 우위·ETH 약세를 따로 잡음.
  - 돈의 흐름: ETF 뒤 미국 수요의 예측력이 커진 재료를 이미 사용.
- 결론: 신호는 고정, 적응은 '크기(변동성)·코인별 방향·흐름'이라는 구조에 맡김. 성적이 몇 달 나빠도 설정을 바꾸지 말 것.
""")
with tab_info.expander("△ 프랙탈 예측 검증 — ETF 보정까지 넣은 '닮은 차트' 기법 (11-19)", expanded=False):
    st.markdown("""
지금 차트와 닮은 과거 구간을 찾아 그 뒤 흐름으로 예측하는 기법을 두 가지로 만들고, 2019년부터 5일마다 **그때까지 끝난 과거만으로** 예측해 맞혔는지 봄 (BTC·ETH, 다음 10·30·60일).

| 기법 | 보정 | ETF 전 30일 상관 | ETF 후 30일 상관 |
|---|---|---|---|
| 경로 겹치기 (60·120일 모양) | 없음 → 크기(변동성) → 시간 0.5~2배 → 17개 코인 → 상황(낙폭·200일선) | −0.11 ~ +0.05 | −0.15 ~ +0.09 |
| 파동 뼈대 겹치기 (고점·저점 4개 + 진행 중 파동) | 크기·기간·미확정 되돌림·상황 | −0.14 ~ +0.02 | −0.18 ~ +0.08 |
| (비교) 단순 추세 방향 | — | **+0.12** | +0.05 |

- 30개 넘는 조합 모두 우연 범위(2σ ±0.26~0.37) — 의미 있게 맞힌 칸 없음. 교차 검토: 앞날 정보 사용·예측력을 가리는 오류 없음 (시간 배율 크기 오류는 고친 뒤 다시 돌려도 같음).
- ETF 보정(변동성으로 크기 맞추기, 시간 늘이고 줄이기)도 예측력을 만들지 못함. 닮은 모양 뒤 흐름이 반반으로 갈리고, 모양에 담긴 정보는 이미 추세가 씀.
- **다른 코인 사례는 BTC·ETH에 오히려 반대로 작동**(−0.08~−0.29): 알트는 하락장에서 계속 빠지는 경향 → 알트가 많이 섞인 '비슷한 자리 기본 확률'(예: 1년 최저 갱신 81%)은 BTC엔 상한으로 볼 것.
- 결론: 프랙탈은 **예측이 아니라 시나리오 지도**(어디서 무효화되는지, 어느 가격대가 갈림길인지)로 쓰고, 진입·청산은 확인 신호(앱 추세 전환, 핵심 가격 종가 이탈·회복, 코인베이스 프리미엄 전환)로.
""")
with tab_info.expander("△ 돈의 흐름 3차 — 누가 사고파나, 다섯 그룹과 엇갈림 (11-19)", expanded=False):
    st.markdown("""
바이낸스 4H 2018-06~2026-11 · 다음 1주·3주 수익 순위상관 (과거 수익·지금 흐름 점수를 뺀 부분 상관, 시간 어긋낸 우주, 앞뒤 절반·두 코인)

| 그룹 | 재료 | 1주 상관 | 판정 |
|---|---|---|---|
| 해외 개인·테더 | **테더 프리미엄** (앱 사용 중) | **+0.14** (p=0.00) | 가장 강함 |
| 미국 현물 | **코인베이스 프리미엄** (앱 사용 중) | +0.08 (p=0.02) | 유지 |
| 레버리지 개인 | 전체 계정 롱숏 (개미가 롱에 몰리면 ↓) | −0.08 · 3주 −0.12 | 후보 → 탈락 (아래) |
| 대기 자금 | USDC 30일 공급 증가 | +0.05 · 3주 +0.10 | 2018~22 주머니 −0.33 → 탈락 |
| 한국 개인 | 김치 프리미엄·업비트 거래 비중 | +0.01~+0.04 | 우연 범위 |
| 레버리지 | 펀딩·선물 프리미엄·미결제약정·고래 롱숏 | −0.03~+0.03 | 우연 범위 |

- **경우의 수 표**: 미국이 팔고(흐름 낮음) 개미가 롱에 몰린 칸이 3주 뒤 −0.50(변동성 단위)으로 가장 나빴고, 반대 칸은 +0.14. 하지만 곱해지는 효과는 아님(상호작용 p=0.50) → 따로 더해지는 두 효과.
  흐름×펀딩, 흐름×김프, 흐름×USDC, 흐름×미결제, 가격×미결제 네 칸(새 롱·숏 정리·새 숏·롱 청산) 모두 우연 범위.
- **개미 롱숏 반대 주머니**: 바로 알면 비트겟 +0.06·바이낸스 +0.13이지만 6시간~2일 늦게 알면 −0.01~−0.13 → 탈락. 앱 서버(미국)에서는 바이낸스 선물 자료가 막혀 있고, OKX·비트겟 대체 자료는 6개월 이하라 검증 불가.
- **지금 흐름 점수 다듬기** (두 재료 섞는 비율·엇갈릴 때 처리 8가지): 테더만 쓰기가 세 구간 모두 +0.04~+0.29로 가장 가까웠지만 엄격 기준 미달, '센 쪽 따라감'은 비트겟 +0.10이 바이낸스 같은 기간에서 −0.04 → **지금(½·½) 유지**.
""")
with tab_info.expander("△ ETF 전후 — 시장이 어떻게 바뀌었나 · 역사 속 같은 변화 · 2032년까지 경우의 수 (11-18)", expanded=False):
    st.markdown("""
**① 숫자로 본 변화** (코인베이스 1시간 봉 · 옛날 2015~19 · ETF 전 2020~2024-01 · ETF 후 2024-01-11~)

| | 옛날 | ETF 전 | ETF 후 |
|---|---|---|---|
| BTC 연 변동성 (2022~24 이미 55% → ETF 이전부터 이어진 하락 추세) | 75% | 69% | **47%** |
| BTC 하루 ±5% 넘는 날 | 55일/년 | 44일/년 | **19일/년** |
| 미국 정규장(23~06시 KST) 변동 비중 | 25% | 26% | **39%** |
| 코인베이스 거래대금 비중 (바이낸스 현물 대비) | 19~27% | 10~26% | **27~36%** (계속 증가) |
| 나스닥 하루 상관 (주말 보정) | +0.03 | +0.41 | +0.43 (2025~26 +0.5) |
| 앱 샤프 BTC · ETH (배율 1, 흐름 주머니 없음) | 2.15 · 2.26 | 1.58 · 1.44 | **1.21 · 1.94** |
| 코인베이스 프리미엄 → 1주 수익 상관 BTC · ETH | +0.10 · +0.13 | +0.05 · +0.06 | **+0.10 · +0.14** |
| 테더 프리미엄 → 1주 수익 상관 BTC · ETH | — | +0.08 · +0.15 | **+0.12 · +0.16** |

- 변동은 줄고 미국 시간·미국 거래소로 몰림 → **미국 현물 수요(코인베이스·테더 프리미엄)의 예측력이 ETF 뒤 오히려 커짐**. 앱 '돈의 흐름'이 ETF 시대 핵심 재료.
- BTC는 추세가 약해지고(60~180일 방향 → 다음 1주 적중 48~53%) ETH는 여전히 추세형(60일 분산비 1.43). 두 코인을 따로 보는 이유.
- 교차 검토로 뺀 것: 첨도 비교(2020-03-12 하루 −49%가 만든 차이), '미국 정규장 수익 0%'(표준오차 ±17%/년, 우연 범위).

**② 2024-01 → 2026-11 흐름**
- ETF 출시 46.7k → 2025-10-06 **126k** (ETF 자산 정점 1,695억 달러) → 10-10 사상 최대 청산 190억 달러 → 2026년 ETF 순유출(연초 이후 −20억 달러, 6월 −45억 달러 사상 최악), 헤지펀드 베이시스 청산(13F 보유 35.5만→30.7만 BTC), Strategy 매수 급감(분기 8.5만→0.7만 BTC)·첫 매도 → 2026-07-01 **57.7k (−54%)** → 3분기 +43% 반등(86k) → 11월 65k.
- 지금 배경: 연준 12월 인상 확률 91%, 미 10년물 5%대, 달러 19개월 고점, ETF 2주 연속 −10억 달러, IBIT 보유자 평균 손실, Strategy 평균 단가 75.5k(시세 아래), 코인베이스 프리미엄 음수 70일 넘게 이어짐.

**③ 역사 속 같은 변화** — '접근성·제도 혁명 → 새 돈이 몇 년 몰림 → 새 돈이 멈추면 깊은 하락 → 긴 바닥 → 다른 매수자가 다음 시대를 엶'

| 사건 | 붐 | 붕괴 | 다시 신고가 |
|---|---|---|---|
| 브레턴우즈 종료 1971 → 금 | 41→850달러 (20배, 9년) | 명목 −60%·실질 −80% (19년) | 실질 기준 2025년 |
| 원자재 지수 붐 2000~08 → 유가 | 147달러 | −75% (5개월) | — |
| 닷컴 2000 → 나스닥 | 5,048 | −78% (31개월) | 15년 뒤 (2015) |
| 금 ETF(GLD) 2004 | +341% (7년) | −45% (4년, ETF 1,000톤 매도) | 9년 뒤 (2020) |
| **BTC 현물 ETF 2024** | **2.7배 (21개월)** | **−54% (9개월)** | ? |

- BTC는 같은 길을 훨씬 빨리 지나는 중. 블룸버그 발추나스(2026-07): "금처럼 큰 상승 뒤 긴 침체 가능 — GLD는 2011년 뒤 8년 박스".
- 다른 점: 공급이 정해져 있고 반감기 사이클이 아직 살아 있음, 그리고 하락 폭이 사이클마다 얕아짐.

**④ 반감기 사이클** (고점·저점은 지나고 나서 찾은 값)

| 반감기 | 고점까지 | 고점 배수(반감기 가격 대비) | 고점→저점 | 저점까지(반감기 뒤) |
|---|---|---|---|---|
| 2016-07 | 526일 (2017-12) | 30배 | −84% (363일) | 889일 |
| 2020-05 | 547일 (2021-11) | 7.9배 | −77% (377일) | 924일 |
| 2024-04 | 534일 (2025-10) | **2.0배** | **−54%** (267일, 지금까지) | 801일 (지금까지) |

- 고점 시기는 세 번 다 18개월 전후로 맞았고, 오름폭·하락폭은 크게 줄어듦. **지금은 반감기 뒤 942일 — 앞 두 번의 바닥 시기(889·924일)를 막 지남.**
- 분석가 의견은 갈림: 사이클 유지파(힐버트·갤럭시) 10월 전후 40~46k 바닥 예상 / 사이클 변화파(비트와이즈·SC) 6~7월이 바닥.

**⑤ 2026-11 → 2032 경우의 수** (앱은 롱·숏 추세 추종이라 하나를 맞힐 필요는 없음 — 경우마다 앱이 어떻게 되는지가 중요)

| 경우 | 줄거리 | 알아차리는 신호 | 앱은 |
|---|---|---|---|
| A 사이클 유지·진폭 감소 | 2027 회복 → 2028-04 반감기 → 2029 하반기 고점 → 2030 하락장 | 프리미엄 양수 전환, ETF 순유입 재개 | 2027~29 롱 추세, 2030 숏 추세에서 수익 |
| B 금 2011형 긴 박스 | 수년간 50~100k 오르내림 | ETF 유출 지속, 반등마다 프리미엄 음수, Strategy 매도 | **가장 불리** (2021·22년처럼 샤프 0.1~0.4) → 배율 낮추기 |
| C 통화 전환 가속 | 달러 약세·국부펀드·중앙은행 매수로 이른 신고가 | 달러 지수 하락, 금·BTC 동반 강세 | 롱 추세에서 큰 수익 |
| D 한 번 더 하락 | 매파 연준·고금리·강제 매도로 57.7k 이탈, 40~46k | 57.7k 종가 이탈, 프리미엄 음수 지속 | 숏 추세에서 수익 (2018·22 숏 몫 +0.23~+0.30) |

**⑥ 어느 시기에 비중?** 앱 국면별 샤프(BTC 2015~2026): 반감기~1년 1.73 · 1년~540일 **2.47** · 540~900일(하락장) **0.90** · 900일~다음 반감기 1.99.
- 국면별로 크기를 바꾸는 규칙(1.25/1.25/0.75/1)은 다섯 구간 모두 +0.05~+0.15였지만 **교차 검토에서 기각**: 경계(540·900일)가 같은 고점·저점에 맞춘 값이고, 경계를 450/810·620/1000일로 옮기면 ETF 뒤 성적이 −로 뒤집힘. 사이클도 3번뿐.
- 대신 '위험 달력'으로만 사용: **2029-10 ~ 2030-10 (역사적 고점 뒤 하락장 구간)** = 앱이 가장 약했던 시기이자 목표 시점(2030~32) 바로 앞 → 그때 자산이 목표 근처면 이익 일부 인출·배율 낮춤을 미리 정해 두기.

**⑦ ETF 시대에 통하는 차트 읽기** (일봉 신호 뒤 10·30일 수익, 변동성으로 나눈 값 · BTC·ETH × 세 구간)
- **55일 고점 종가 돌파 → 계속 오름** (BTC ETF 뒤 30일 +0.50) · **20일 저점 종가 이탈 → 계속 내림** (ETH ETF 뒤 30일 −0.61).
- **20일 저점 근처에서의 반등 롱(꼬리 회복·스프링 포함)은 6칸 모두 −** — 저점 근처는 반등보다 한 번 더 빠지는 쪽이 많았음. 교차 검토: 스프링만의 효과가 아니라 '저점 근처 약세' 한 가지 효과이고, 겹치는 신호를 빼면 표본 20~25개라 크기는 불확실. → **지지선 반등 롱은 추세가 돌아선 걸 확인한 뒤**(4시간·일봉 방향 전환, 20일 고점 회복).
- 과열(20일선 +1.5σ 위)은 되돌림보다 이어짐 → 과열 숏 금지. 꼬리만 넘은 가짜 돌파 숏도 효과 없음.
- 변동성이 47%로 줄어 하루 ±5% 날이 19일/년 → **% 손절·목표 대신 ATR(평균 변동폭) 기준**. 큰 움직임은 한국 새벽(23~06시)에 몰림.

**⑧ 시험했지만 넣지 않은 것** (ETF 전 −/+ 와 ETF 후가 엇갈림): 나스닥 20·60·200일 추세 문, 주말 크기 ±25%, 숏 크기 ½, 최근 성적 따라 코인 비중, 반감기 국면 크기.
- **ETF 일별 자금 흐름 (11-18 추가 검증, 2024-01-11~2026-11-16 731거래일, 파사이드 표와 일치)**: 다음 1일·1주 예측력 0 (흐름이 지난 1주 가격을 따라감, 상관 +0.5).
  다음 3주는 '가격이 부른 것보다 많은 흐름'이 BTC·ETH +0.16·+0.20 (과거 수익·앱 흐름 점수를 빼도 유지, 우주 p=0.01)이었지만,
  앱 위에 주머니(×¼~¾)·확신 조절(같은 쪽 크게·반대 작게) 27가지로 넣으면 샤프 −0.35~+0.03 (우주 p 0.31~0.78) → **넣지 않음**. 앱 흐름 점수와 상관 +0.47 — 이미 코인베이스·테더 프리미엄과 추세가 담고 있는 정보.
""")
    try:
        st.dataframe(pd.DataFrame(CYS["calendar"]).drop(columns=["시험 크기"]), hide_index=True, width="stretch")
        st.caption("반감기 사이클 달력 (2028·2032 반감기 날짜는 추정, 국면 경계는 과거 세 번에서 본 값이라 앞으로 어긋날 수 있음)")
    except Exception:
        pass
with tab_info.expander("△ 설정값 조율 — 숫자 20종·조합 500개를 세 구간에서 (11-17)", expanded=False):
    st.markdown("""
지금 방식의 모든 숫자(추세·호흡 비중, 보는 기간, 변동성 계산, 완충 폭, 흐름 정렬 가중, 파동 차수·배수, 돈의 흐름 비중·한계, 추적 부분익절 거리·몫·시작점, 숏 크기)를 바꿔 봄.
**고르기** = 코인베이스 2015~2022-07 · 바이낸스 2018-06~2022-07 / **확인** = 비트겟 무기한 2022-08~. 채택은 세 구간 모두 좋아지고 이웃 값도 같은 방향일 때만.

**① 하나씩 74가지** — 세 구간 모두 +0.05 이상은 0개. 세 구간 모두 +인 것은 2개(완충 폭 0.2, 숏 절반 크기 — 뒤쪽은 수익이 줄어 제외).
- 추세·호흡 비중, 보는 기간, 파동 차수(ATR×4), 돈의 흐름 비중(½), 추적 부분익절(2ATR·절반)은 지금 값이 확인 구간에서 가장 좋거나 이웃과 차이 없음.
- 흐름 정렬 역가중은 구간마다 정반대: 끄면 2015~22는 +0.5, 2022-08~는 −0.4. 최근 장세에 기대는 규칙이라는 뜻 → 그대로 두되 가장 조심할 부분.

**② 조합 500개** (2~5개 값을 한꺼번에 바꿈)
- 고르기 구간 상위 25개(평균 +0.37) → 확인 구간 평균 **−0.47**. 과거에 맞출수록 최근엔 나빠짐(두 구간 개선의 상관 −0.10).
- 확인 구간에서 지금 기본보다 나은 조합은 9%, +0.10 이상은 2% → 지금 값은 이미 꼭대기 근처이고, 더 맞추는 건 우연을 고르는 일.

**③ 채택 1개 — 완충 폭 0.15 → 0.175** (목표 크기가 이만큼 넘게 달라질 때만 수량 변경)

| 완충 폭 | 코인베이스 2015~22 | 바이낸스 2018~22 | 비트겟 2022-08~ | 수량 바뀌는 횟수 (비트겟) |
|---|---|---|---|---|
| 0.16 | +0.09 | +0.12 | +0.08 | 374→363번/년 |
| **0.175** | **+0.16** | **+0.13** | **+0.11** | 374→349번/년 |
| 0.19 | +0.18 | +0.15 | +0.08 | 374→335번/년 |
| 0.20 | +0.11 | +0.19 | +0.04 | 374→323번/년 |

이웃 네 값 × 세 구간 12칸이 모두 +, 이유도 분명(자잘한 수량 변경이 줄어 수수료 절약). 비트겟 구간 연 +47%→+49%, 낙폭 −12% 그대로. 작은 개선이며 수익을 크게 바꾸지는 않음.
""")
with tab_info.expander("△ 수익 재검토 3차 — 온체인·거시 재료 28개와 목표 계획 (11-17)", expanded=False):
    st.markdown("""
**① 아직 안 써 본 재료 28개** — 온체인(활성 주소·거래 수·MVRV·거래소 입출금·해시레이트), 거시(나스닥·VIX·금리·달러·순유동성·신용 스프레드), 공포탐욕.
판정은 전과 같음: 1주·3주 뒤 수익과의 순위상관, 과거 수익을 뺀 부분 상관, 시간 어긋낸 우주 p, BTC·ETH와 앞뒤 절반이 같은 부호인지.

| 재료 | 1주 상관 | p | 판정 |
|---|---|---|---|
| 거래소 순입금 7일·30일 (코인이 거래소로 들어옴) | −0.09 · −0.07 | 0.00 · 0.03 | 두 코인·앞뒤 모두 같은 부호 → 새 정보 |
| 장단기 금리차 (10년−2년) | +0.11 | 0.00 | 통과하지만 9년에 큰 굴곡 몇 번뿐인 느린 값 |
| MVRV 30일 변화 · 가격−활성주소 | +0.08 · +0.09 | 0.03 · 0.01 | 과거 수익을 빼면 0 → 추세의 다른 표현 |
| 나스닥·VIX·달러·실질금리·순유동성·활성 주소·거래 수·공포탐욕 | −0.03~+0.05 | 0.2~0.9 | 우연 범위 |

**② 주머니로 넣어 보면** (지금 기본 = 흐름 주머니 + 추적 부분익절 위에)
- 거래소 30일 순유출 ×½: 바이낸스 2018-06~2022-07 샤프 1.50→1.92 (우주 p=0.00) · 비트겟 2022-08~ 2.15→2.30, 연 +47%→+55%, 낙폭 −12% 그대로 (p=0.03). 주머니 단독은 BTC·ETH 9년 중 8년이 +.
- 그러나 창을 14·21·45·60·90일로 바꾸면 비트겟에선 −0.02~+0.04, BTC 단독은 1.93→1.88 → **엄격 기준 미달**. 과거 온체인 자료는 거래소 주소가 나중에 보정된 값이라 실시간보다 좋게 보일 수 있음.
- 장단기 금리차 ×½: 2.15→2.28이지만 최근 1년 1.71→1.26 · 2026년 손실 → 넣지 않음. 달러 60일: +0.06.
- 고르는 절차까지 검증(매 분기 그때까지 자료로만 재료 선택): 앱 위에 +0.11, 지금 기본 위에 ×¼ +0.06 · ×½ −0.06 → **새 재료의 실제 몫은 샤프 +0.05 안팎**.
- 결론: 카드에 '거래소 30일 순유출/순입금' 칩으로 **표시**, 크기 반영은 설정의 시험 옵션(×¼, 기본 끔).

**③ 목표까지 — 수익을 좌우하는 건 재료가 아니라 배율과 '검증 성적이 실전에서 얼마나 남느냐'** (내 수익 탭 '목표 계획')
- 지금 기본의 4시간 손익을 한 달 덩어리로 다시 뽑아 2032년 말까지 4,000번 (시작 164 USDT + 매달 70):

| 배율 | 과거 그대로: 중앙 · 50억 확률 | 수익 절반: 중앙 | 우위 없음: 중앙 | 도중 낙폭 (보통 → 절반 세계) |
|---|---|---|---|---|
| ×1.5 | 0.7억 · 0% | 0.19억 | 0.07억 | −20% → −28% |
| ×2 | 1.5억 · 0% | 0.25억 | 0.06억 | −27% → −38% |
| ×3 | 7.7억 · 10% | 0.44억 | 0.05억 | −40% → −55% |
| ×4 | 36억 · 43% | 0.68억 | 0.04억 | −51% → −69% |
| ×6 | 530억 · 80% | 1.15억 | 0.03억 | −69% → −85% |

- 넣는 돈 합계는 약 730만원. 50억은 '검증 성적이 그대로 이어지고 + 배율 4 이상 + −50~−70% 낙폭을 버팀'이 모두 맞아야 나옴. 수익이 절반만 나오면 어떤 배율도 50억은 1~8%.
- 시험한 배율 규칙: 입금 반영 배율(자산이 작을 때만 높게) → 같은 낙폭의 고정 배율과 거의 같음. 성적 확인 뒤 한 칸씩 올리는 사다리 → 좋은 세계에서 ×4의 절반(18억), 나쁜 세계에선 ×2와 비슷하지만 낙폭은 더 큼 → 고정 ×3보다 낫지 않음. 둘 다 채택 안 함.
""")
with tab_info.expander("△ 재분석 — 가격 모양 말고 '돈이 실제로 들어오나' (BTC·ETH, 11-09)", expanded=False):
    st.markdown("""
**왜 다시 봤나**: 지금까지의 분석(추세·호흡·파동·패턴·거시·지배력·우주 리듬·심리)은 모두 **같은 4시간 가격**에서 뽑은 값이었고, 결국 '추세 추종 하나'로 수렴함.
그래서 이번엔 가격이 아닌 재료로 다시 봄 — 바이낸스 체결 기록(시장가 매수·매도), 선물 펀딩비·프리미엄·미결제약정·롱숏 비율(2021-12~), 코인베이스·테더 가격 차이, 옵션 내재 변동성(DVOL), 시각·요일, ETH/BTC 짝.
판정도 바꿈: 규칙 샤프 대신 **정보계수(IC) = 값과 다음 1·3·7일 수익의 순위상관**, 시간만 어긋낸 우주 200번으로 우연 기준, 앞·뒤 절반과 BTC·ETH 모두 같은 부호인지.

**① 무엇이 다음 1주(42봉)를 맞히나** (BTC·ETH 평균 IC, 0.05 넘으면 쓸 만한 수준)

| 재료 | IC (1주) | 우연 p | 앞·뒤·두 코인 일관 | 성격 |
|---|---|---|---|---|
| **테더 프리미엄** (코인베이스 USDT−1) | **+0.139** | 0.00 | ○ | 코인 사려는 달러 수요 |
| **코인베이스 프리미엄** (미국 현물 − 해외) | **+0.104** | 0.00 | ○ | 미국 현물 매수세 |
| 선물/현물 거래량 비 (바이낸스) | +0.082 | 0.01 | ○ | 빚 낸 참여 (비트겟 자료로는 재현 안 됨) |
| 전체 계정 롱숏 비율 (개미 쏠림) | −0.075 | 0.02 | ○ | 개미가 롱에 쏠리면 하락 (실시간 장기 자료 없음) |
| 펀딩비 · 선물 프리미엄 · 미결제약정 · 고래 롱숏 · 옵션 DVOL | −0.05~+0.06 | 0.1~0.6 | 일부 | 약하거나 들쭉날쭉 |
| 시장가 순매수 · 거래량 급증 · 체결 크기 | ±0.02 | | | 거의 없음 |
| 시각·요일 (9년, 1시간 봉) | — | | 62개 중 1개만 | 없음 |
| ETH/BTC 짝 매매 | 샤프 앞 2.09 → 뒤 0.23 | | ✕ | 최근 무너짐 |

- 두 프리미엄은 **과거 수익을 빼도 IC가 그대로**(0.055~0.16) → 지금 앱(추세)과 다른 정보. 앱 수익과의 상관 0.3 수준.
- 연도별로는 2019~2020·2022·2025에 약하거나 반대 → 늘 맞는 건 아님.

**② 앱에 붙이기 — 주머니(따로 더함)가 기울이기(곱함)보다 나음**
- 바이낸스 2022-06~ (흐름 4종): 1.58 → 1.89 · 고르는 절차까지 매 분기 '그때까지 자료'로 다시 한 걷기 검증: 1.58 → 1.63~1.73 (선택 편향을 뺀 현실값).
- **실시간으로 구할 수 있는 재료만**(코인베이스·비트겟, 6시간 봉)으로, 앱이 쓰는 **비트겟 무기한 2022-08~**:

| | 지금 앱 | + 돈의 흐름 주머니 ×0.5 |
|---|---|---|
| 샤프 (앞/뒤 · 3등분) | 1.77 (1.73/1.82 · 1.67/1.91/1.71) | **1.95** (2.02/1.89 · 1.81/2.04/2.01) |
| BTC · ETH | 1.58 · 1.51 | 1.73 · 1.79 |
| 지난 1년 | 1.02 | 1.71 |
| 연 수익 · 최대 낙폭 | +36% · −11% | **+54%** · −16% |
| 시간 어긋낸 우주 300번 | | p = 0.027 |

- 주머니 ×0.25 · ×0.75는 엄격 판정 한 칸씩 미달(1.87 · 1.86) → 가운데 0.5.
- 주머니 단독 연도별 샤프: 2022 −1.5 · 2023 +1.6 · 2024 +2.1 · 2025 −0.4 · 2026 +1.5.

**③ 하루 기하 성장 (비트겟 2022-08~, 봉 안 반대쪽 끝 청산 반영)**

| 배율 | 지금 앱 | + 돈의 흐름 |
|---|---|---|
| 1.5 | 0.12% (낙폭 −17%) | **0.17%** (−23%) |
| 3 | 0.23% (−32%) | **0.31%** (−41%) |
| 4 | 0.29% (−41%) | **0.39%** (−51%) |
| 5 | 0.34% (−49%) | 0.45% (−60%) |
| 8 | 0.43% (−69%) | 파산 |

- 같은 낙폭에서 비교하면 하루 +0.03~0.05%p. 1%에는 여전히 못 미침(현실적 상한 0.3~0.4%).
- 주의: 테더·코인베이스 자료가 2021-10부터라 검증 기간이 4.3년뿐, 그중 좋은 시기 비중이 큼.

**⑤ 신뢰도와 익절·손절 다듬기 (11-10)**
- **신뢰도 모형**: 점수 크기·추세/호흡 성분·주봉·일봉 일치·파동 국면·방향 나이·시작 뒤 유리하게 간 정도·효율비·변동성으로 '지금 방향이 7일 뒤 수익일 확률'을 매년 그 전 해까지로 배워 다음 해를 맞힘.
  바이낸스 2019~ 표본 밖 구별력(AUC) **0.50 = 못 맞힘** · 비트겟 2023~에 돈의 흐름 일치를 더하면 0.56 (2024 0.56 · 2025 0.50 · 2026 0.64). 신뢰도로 크기를 바꾸면 오히려 나빠짐(1.65→1.51 등).
  → 카드의 **신뢰도 = 돈의 흐름이 내 포지션과 같은 쪽인지** (강하게 같은 쪽 높음: 맞음 59%·+2.5% / 보통 45~48% / 강하게 반대 낮음: 37%·−2.0%). 크기에는 안 씀.
- **부분손절 따로 두기**(불리 1·1.5·2·3ATR → ½): 세 데이터 모두 효과 없음 → 손절은 앱의 전환 가격이 맡음.
- **고정 부분익절**(유리 3·5·8ATR → ½): 모두 나빠짐 — 크게 가는 추세를 일찍 줄임.
- **추적 부분익절**(유리 2ATR 이상 간 뒤 최고점에서 2ATR 되돌리면 ½) → **채택 (기본 켬)**:

| | 지금 | + 추적 부분익절 |
|---|---|---|
| 비트겟 2022-08~ | 1.95 · 연 +54% · 낙폭 −16% | **2.15** · +47% · **−12%** (엄격 통과) |
| 바이낸스 2017-08~ | 1.62 · +31% · −15% | 1.72 · +27% · −12% |
| 코인베이스 11년 | 2.04 · +41% · −14% | 2.08 · +33% · −12% |
| 하루 성장 (비트겟, 낙폭 −50% 근처) | 배율 4: 0.39% (−51%) | 배율 5: **0.44%** (−50%) |

  이웃: 1.5·2.5ATR, 남기는 몫 ⅓·⅔ 모두 비슷하게 좋아짐. 같은 배율이면 연 수익은 줄고 낙폭이 더 크게 줄어듦 → **같은 낙폭이면 배율을 한 단계 올릴 수 있음** (1.5 대신 2가 예전 1.5와 같은 낙폭).
- **펀딩비 (11-16 확인)**: 앱은 거의 늘 포지션이 있지만 롱 ~55%·숏 ~45%로 갈리고 평균 크기는 자본의 ⅓ 안팎. 펀딩이 +일 때 롱은 내고 숏은 받아 상쇄됨.
  실제 8시간 펀딩 기록(바이낸스)으로 다시 계산: 비트겟 2022-08~ 배율 1.5에서 연 −1% 안팎 (연 +81% → +79%, 샤프 2.19 → 2.16) · 2020~21 과열장은 연 −4~−6%.
  지금까지 모든 검증은 '롱만 연 10% 냄, 숏은 못 받음'으로 더 불리하게 계산해 왔음 → 실제 펀딩이 가정보다 조금 덜 깎음. 카드에 지금 펀딩과 하루 금액 표시.
- 카드의 말: **진입 · 추가 · 부분익절 · 부분손절 · 익절 · 손절 · 뒤집기 · 유지 · 관망**. 익절/손절은 평단(앱이 그 방향을 시작한 마감가, 또는 설정에서 넣은 내 평단) 대비 그 가격에서 수익이냐 손실이냐로 가름.

**④ 경우의 수 재검토 (2차, 11-09 오후) — 더 나은 길이 있나**

| 시험한 것 | 결과 |
|---|---|
| 김치 프리미엄 (업비트 ÷ 코인베이스×환율, 2017~) | IC +0.02 (우연 p 0.4~0.7) — 정보 없음 |
| 스테이블코인 발행 증가 7·30일 (2017~) | IC +0.04 (p 0.3~0.4) — 약함 |
| 미결제약정 × 가격 4분면 (새 돈 / 청산) | BTC·ETH가 서로 다른 방향 — 기각 |
| 앱이 방향을 바꿀 때 흐름이 같은 쪽이면 믿기 | 전환 뒤 구간 손익 차이 없음 — 기각 |
| 흐름 쓰는 법 10가지 (강한 반대면 앱 0·½, 같은 쪽 1.5배, tanh, 계단, 기울이기, 1일 프리미엄, 7일 변화 섞기) | 바이낸스 2018-06~2022-07에서 고르고 비트겟 2022-08~에서 확인 → **지금 기본(주머니 0.5)을 이긴 것 없음** |
| CME 주말 갭 메우기 | 5일 안에 60~64% 메워지지만 메우는 쪽으로 걸면 손실(BTC 72시간 −0.26%) — 변동성 때문이지 돈이 되는 패턴 아님 |
| 옵션 만기(매달 마지막 금요일) 전후 | 만기 뒤 1주 +1.1~2.0% vs 평소 +0.4~0.6%, 표준오차 범위 안 — 참고만 |
| 변동성 예측으로 크기 (HAR · 느린 σ · DVOL 섞기) | DVOL 반반이 +0.07, 나머지 나빠짐 — 기각 |
| 펀딩비 받기 (현물 롱 + 무기한 숏) | 2020~21 연 17~38% → 2025~26 연 2~5% — 지금은 할 가치 낮음 |

- **조심할 점**: 테더 자료가 없던 2018-06~2022-07에 코인베이스 프리미엄만으로 주머니를 붙이면 앱이 1.73 → 1.62로 오히려 나빠짐. 지금의 효과는 대부분 **테더 프리미엄**과 2022년 이후(현물 ETF·기관 시대)에서 나옴 → 시대가 바뀌면 약해질 수 있음.
- **실전용 경우의 수** (비트겟 2022-08~, 앱 포지션 × 돈의 흐름 → 다음 7일 그 포지션 손익): 강하게 같은 쪽(시간의 18%) **+2.5% · 맞음 59%** / 약하게 같은 쪽 +0.2% · 48% / 약하게 반대 −0.1% · 45% / 강하게 반대(6%) **−2.0% · 37%**. 카드의 '지금 경우' 줄이 이 표.
""")

with tab_info.expander("△ 엘리어트 파동 다시 세기 — 5파·3파 판별법 · ABC·플랫 경우의 수 (BTC·ETH 11년, 11-09)", expanded=False):
    st.markdown("""
**바로잡기**: 지난번 '5파는 약하다와 반대'는 **같은 방향 꼭짓점이 다섯 번 이상 이어진 것**을 센 값이라 엘리어트 5파가 아니었음. 이번엔 규칙(2파는 시작점 안 깸 · 3파가 가장 짧지 않음 · 4파는 1파와 안 겹침)을 통과한 충격파만 5파로 셈.
파동 크기 = 변동성 단위 (4시간 ATR의 2배 소 · 4배 중 · 8배 대).

**① 규칙대로 센 5파 — 정말 약한가** (실제 vs 방향만 무작위로 섞은 거울 우주 60개)

| | BTC | ETH | 무작위 | 판단 |
|---|---|---|---|---|
| 5파가 3파보다 짧음 (중파동) | 73% | 76% | 5파/3파 0.59 (실제 0.65·0.68) | 규칙(3파가 가장 짧으면 안 됨)이 만든 모양 |
| 5파 연장 (다른 파동의 1.618배 이상) | 13% | 22% | 5~6% | **진짜 특징** (무작위 60개 모두보다 높음) |
| 4파 뒤 5파가 3파 끝 못 넘음 (절단) | 45% | 50% | 38% | 약한 특징 |
| 큰 파동 안에 작은 파동 4·8개 (겹침 구조) | 29% | 36% | | 3분의 1만 교과서대로 |

**② 그 '5파'가 사실은 3파였나** (5파 완성 150번, 그 뒤 가격이 어디를 먼저 넘었나)
- 5파 끝을 먼저 넘음(추세 연장) **48%** — 무작위도 48%. 그중 68%는 다시 세면 '0·1·2·3(=옛 5)·4·5' 충격파 → **전체의 약 3분의 1은 사실 3파(또는 연장 5파)였음**.
- 4파 끝을 먼저 깸(교과서대로 조정) 52% → 그 뒤 5파 끝을 다시 넘음 53% / 시작점까지 다 되돌림 45% — 무작위 57% / 41%.

**②-1 5파냐 3파냐 판별법 (11-09, 5개 차수 442번 · 거울 우주 100개)**
- 확인 순간 단서 19개(파동 비율 7 · 시간·속도 · 5파 안 하위 파동 수 · RSI 다이버전스 · 거래량 · 채널 스로오버 · 상위 흐름) + 되돌림이 진행되는 동안 단서 7개(깊이 · 하위 파동 수 · 되돌림이 5파 충격파 모양인지 · 겹침 · 속도) + 공포·탐욕 + 한 단계 큰 차수 국면:
  앞 절반으로 배우고 뒤 절반·다른 코인 맞히기 → **거리 비율 위에 더해 준 정보 0** (최고 +0.26비트/100건, 무작위 우주 상위 5%보다 작음).
- 맞히는 건 **거리 비율** 하나: 지금 가격에서 4파 끝까지 vs 5파 끝까지 → 시험 AUC 0.69. 실제 보정 — 거리 확률 10%→19% · 30%→37% · 50%→51% · 70%→64% · 90%→81% (끝으로 갈수록 덜 극단).
- **판정이 난 뒤는 강하게 갈림** (뒤 7일 = 42봉, 판정 방향으로):

| 판정 | 횟수 | 뒤 7일 평균 / 중앙 | 맞음 | 무작위 우주 |
|---|---|---|---|---|
| 5파 끝 돌파 = **사실은 3파 확정** | 223 | **+5.4% / +1.4%** | 55% | 0 (p=0.00) |
| 4파 끝 이탈 = '5파 끝' 판정 → 꺾인 쪽 따라가기 | 218 | −1.3% / −0.8% | 46% | 손해 |
| 판정 뒤 5파 끝 다시 돌파 = **추세 재개** | 113 | **+7.0% / +6.5%** | 59% | 0 (p=0.00) |
| 판정 뒤 시작점 이탈 = **추세 전환** | 104 | **+6.2% / +3.6%** | 62% | 0 (p=0.00) |

- 상승·하락, BTC·ETH, 앞·뒤 절반, 차수 5개 모두 같은 방향. → **극점(5파 끝·시작점) 돌파만 믿고, 중간(4파 끝) 이탈은 믿지 않기.**
- 앱 크기 규칙(판정 뒤 7일 그 방향 1.5배·반대 ½)으로 넣으면 11년 2.04 → 2.12 (앞 +0.10 · 뒤 +0.05 · BTC +0.07 · ETH +0.08), 비트겟 5년 1.55 → 1.57 — 엄격 기준(+0.10) 미달 → 크기엔 안 쓰고 차트 위 '5파·3파 판별' 줄로만 표시.

**③ 조정 파동 (ABC 지그재그 · 정규/확장/러닝 플랫 · 삼각형)**
- 비율: 러닝 플랫 29~33% · 기타 조정 31~37% · 지그재그 12~19% · 확장 플랫 12~14% · 정규 플랫 6~8% · 삼각형 거의 없음 → **무작위와 거의 같음** (30·31·18·16·4%).
- 조정이 끝난 뒤 추세 재개 비율도 무작위와 비슷 (러닝 플랫 76~100% vs 93% · 지그재그 0~10% vs 15%).
- 패턴별 매매(지그재그·플랫·삼각형 끝 재진입, 교대 원칙 5파, 절단 5파 뒤 역추세): 대부분 샤프 0 근처, 앞·뒤 절반 뒤집힘. 앱에 더하면 12개 모두 기각.
- **거래량까지 본 조정 돌파 (11-10, 바이낸스 현물 2017-08~, 447번)**: 추세 뒤 조정(지그재그·플랫·삼각형)이 끝나고 범위를 처음 벗어나는 봉.
  추세 쪽으로 돌파한 비율 43% — 무작위 44%와 같음 (플랫 61% vs 64%, 지그재그 35% vs 36%) → **모양으로 방향은 못 맞힘**.
  하지만 '조정 동안 거래량이 줄고(뒤 절반/앞 절반 < 0.85) 돌파 봉 거래량이 1.5배 이상'인 117번은 돌파 쪽으로 7일 평균 +0.54σ(+2.3%), 무작위 +0.01 (p=0.00), BTC·ETH·앞뒤 절반 모두 + · 거래량 확인 없는 330번은 +0.13σ(우연 범위).
  맞은 비율은 39~57%라 평균은 가끔 크게 가는 쪽에서 나옴. 앱 크기에 넣으면 바이낸스 1.62→1.69 · 비트겟 1.80→1.77 → 기각 (추세 신호가 이미 그 돌파를 타고 있음).
- 이전 시험: 삼각형·박스·깃발 돌파(4H 5년) 적중 48~52%, 대칭삼각형 아래 돌파는 오히려 반대(35%) · 변동성 수축(볼린저 폭 하위 20%) 뒤 변동성은 1.2배로 커지지만 첫 돌파 방향은 46~48%.

**④ 경우의 수 엔진 — 꼭짓점이 확인된 순간 국면별로 다음 파동이 직전 꼭짓점을 넘을 확률 (중파동)**

| 국면 | 횟수 | 돌파 (앞 절반 / 뒤 절반) |
|---|---|---|
| 2파 완성 (높은 저점 · 하락이면 낮은 고점) | 615 | **61% / 58%** |
| 4파 완성 (0-4 유효) | 106 | **68% / 60%** |
| A·B파 완성 | 148 | 37~48% |
| 3파 완성 · 5파 완성 | 466 | 20~32% |
| 전체 평균 | | 44% / 45% |

- 앞 절반에서 고른 두 국면(2파·4파 완성)을 그대로 크기 조절에 씀: **새 파동과 앱 방향이 같으면 1.5배, 반대면 ½**, 그 꼭짓점을 종가로 되돌아 넘으면 해제.
- 확인: 같은 개수의 꼭짓점을 무작위로 고른 200번 → 개선 평균 +0.02, 상위 10% +0.09 vs 채택 **+0.16** (무작위가 이 이상 0%). BTC p=0.06 · ETH p=0.01.
- 힘의 출처: '2파 완성만' +0.17 ≈ 채택(+0.16), '4파만' −0.02, 모든 꼭짓점 +0.06(낙폭 −19%), 나머지 이름표 −0.13, 5파 −0.01, 3파 −0.09. → **실제로 일하는 건 높은 저점·낮은 고점 확인 뒤 새 파동** (다우 이론 = 엘리어트 2파).
- 돌파 확률 자체는 무작위 우주에서도 비슷하게 높음 (꼭짓점 정의가 만든 부분). 차이는 터진 뒤 길이: 2파·4파 뒤 새 파동 길이 2.3~2.5 vs 3파·5파 뒤 1.8.

**⑤ 채택 → 설정의 '파동 국면 크기' 기본 켬** (엄격 판정 통과)

| | 지금 앱 | + 파동 국면 |
|---|---|---|
| 코인베이스 11년 샤프 | 1.89 | **2.04** (BTC +0.08 p=0.02 · ETH +0.19 p=0.00) |
| 앞 / 뒤 절반 · 3등분 | 2.66 / 1.16 · 2.69 / 1.58 / 1.43 | 2.81 / 1.32 · 2.86 / 1.72 / 1.59 |
| 지난 1년 | 0.19 | 0.70 |
| 비트겟 무기한 5년 (앱이 쓰는 시세) | 1.36 · 연 +20% · 낙폭 −13% | **1.55** · 연 +30% · 낙폭 −12% |
| 이웃 설정 | | 차수 ATR×3~6 모두 ≥ 1.89, 배수 1.25/0.75~2.0/0.5 모두 ≥ 1.93 |

- 지금 중파동 국면은 카드의 '파동' 줄, 5파·3파 판별은 차트 위 글로 표시.

**⑥ 하루 1%까지** (배율 1.5 → 낙폭 −50% 안쪽 최고 배율, 봉 안 청산 반영)
- 2022~2026: 하루 0.10% → **0.21%** (배율 4, 낙폭 −44%) · 베어트랩까지 0.25%.
- 최근 2년: 0.12% → **0.28%** (배율 4, −43%) · 베어트랩까지 0.31%.
- 가장 좋았던 2016~2018: 배율 10에서 1.03% (−69%) — 1%는 그 시대에만 닿음. 지금 시대 샤프 1.4~1.8 < 필요 2.7.
""")

with tab_info.expander("△ 하루 1% 기하 복리 — 배율별 성장 지도 (11-09 · 파동 국면·돈의 흐름 포함)", expanded=False):
    st.markdown("""
**목표**: 수익일·손실일이 섞인 실제 결과를 복리로 쌓아 하루 평균 기하 성장 1% = 1년 37.8배.
**조건**: 로그 성장의 최대치는 샤프²/2 → 연 샤프 **2.70 이상**(켈리 배율, 낙폭 매우 큼) 또는 3.11(켈리 ½)이 몇 년간 유지돼야 함.

| 배율 | 2022~2026 하루 / 1년 | 최근 2년 하루 / 1년 | 최대 낙폭 |
|---|---|---|---|
| 1 | 0.07% / 1.27배 | 0.08% / 1.34배 | −13% |
| 1.5 (기본) | 0.10% / 1.42배 | 0.12% / 1.54배 | −19% |
| 2 | 0.12% / 1.57배 | 0.15% / 1.75배 | −24% |
| 3 | 0.17% / 1.87배 | 0.22% / 2.22배 | −35% |
| 4 | 0.21% / 2.17배 | 0.28% / 2.73배 | −44% |
| 5 | 0.24% / 2.43배 | 0.33% / 3.28배 | −52% |
| 8~12 (한계) | 0.29% | 0.47% | −72~−88% |
| 12 이상 | 2022~ 파산 (FTX 같은 4시간 급락 한 번) | | |

- 지금 앱 기본(흐름 정렬 역가중 + 파동 국면 크기) 그대로, 비용·롱 펀딩·봉 안 최저가 청산까지 반영한 실제 복리 (BTC·ETH 코인베이스 4H).
- 돈의 흐름 주머니를 더하면(비트겟 2022-08~): 배율 1.5 하루 0.12% → 0.17%, 배율 4 0.29% → 0.39% (낙폭 −41% → −51%) — '재분석' 펼침 참고.
- 가장 좋았던 2016~2018년(샤프 3.14)은 배율 10에서 하루 1.03% (낙폭 −69%) — 1%에 닿은 유일한 시대.
- 지금 시대 샤프 1.4~1.8 → 현실적 최대 하루 0.2~0.3% (1년 2~3배). 베어트랩을 더하면 +0.03~0.04%p.
- 지난 1년 성적으로 배율을 정하는 방식(켈리 ½, 최대 10)도 2022~ 하루 0.12%, 최근 2년 0.21% (낙폭 −54%).
- 1%로 가려면 서로 독립적인 수익원(샤프 1짜리 7~8개)이 필요한데, BTC·ETH(상관 0.9)의 추세 추종은 사실상 하나.
- 표의 배율은 지나고 나서 본 값 — 앞으로도 같다는 보장 없음. 4~5는 자본이 절반까지 줄어드는 구간을 견딜 수 있을 때만.
""")

with tab_info.expander("△ 4원칙 — 이 매매법이 따르는 원리 (5년 검증)", expanded=False):
    st.markdown("""
**① 손실은 짧게, 이익은 길게 — 참. 이 방식의 본질**
- 거래 900개 중 이긴 건 26%뿐. 하지만 평균 이익 +2.5%(8.6일 보유) vs 평균 손실 −0.6%(2.4일) → 손익비 4.4.
- 상위 10% 거래가 순이익 전체(254%)를 만듦. → **작은 손실이 연달아 나도 신호를 건너뛰지 말 것.** 큰 추세 하나를 놓치면 1년 수익이 사라짐.
- 출구를 손봐도(2ATR 조기 손절, 3ATR 추적 연장) 더 좋아지지 않음 — 이미 '틀리면 금방 방향이 바뀌어 작게, 맞으면 길게' 구조.

**② 힘이 다하면 꺾인다 — 위쪽은 거짓, 아래쪽은 반쪽**
- 위로 과열(EMA20보다 3ATR 위)되면 24시간 뒤 더 오른 비율 54~58%. **과열이라고 숏 치면 손해** (과열 역매매 샤프 −1.12).
- 아래로 과열되면 58~59%가 반등하지만, 틀릴 때 훨씬 크게 빠져 9가지 변형 모두 손해. **떨어지는 칼은 잡지 않음.**
- 포스터의 반전 패턴(쌍봉·H&S·쐐기·원형·하모닉) 전체도 손해(샤프 −0.69). 추세는 생각보다 쉽게 안 꺾임.

**③ 모였다가 터진다 — 변동성은 참, 방향은 거짓**
- 변동성이 눌린 뒤(볼린저 폭 하위 20%) 다음 4일 변동성이 1.2배로 커짐.
- 하지만 처음 터진 방향은 46~48%로 오히려 반대가 많음. **첫 돌파를 쫓지 말고, 추세 신호가 확인된 뒤 따라감** (이 방식이 자동으로 그렇게 함).

**⑨ 위에서 아래로 — 큰 흐름의 '전환'은 일봉·4시간으로 미리 보이지만, 다음 주 '방향'은 안 보인다**
- 주봉 방향 × 일봉·4시간이 따르는지 거스르는지 = 8가지 상태. 일봉·4시간이 모두 주봉을 거스르는 '깊은 조정'이면 4주 안에 주봉 흐름이 뒤집힌 비율 70~80%, 세 시간대가 같은 '순풍'이면 30%대 (앞뒤 일관, 구별력 0.65~0.67).
- 하지만 다음 1주 가격 방향은 8개 상태 모두 통계적으로 의미 없음 → 상태만 보고 롱·숏을 정하면 안 됨. 배지의 '상태'는 큰 흐름이 바뀔 가능성을 가늠하는 참고 정보.
- 약한 경향(두 기간 같은 방향, 확정은 아님): 상승 주봉 속 깊은 조정은 다시 오르는 편(+0.9%/주), 하락 주봉 속 짧은 반등 뒤엔 다시 내리는 편.

**⑧ 흐름 정렬의 역설 — 주봉·일봉·4시간이 다 맞을 때가 가장 나쁘고, 4시간이 큰 흐름을 거스를 때가 가장 좋다** (기본 적용)
- 4시간 포지션 성과(5년): 세 시간대 모두 같은 방향(보유 54%) 샤프 0.33|0.60 · 하나만 같음 1.47|1.80 · 일봉·주봉 모두 반대(11%) 1.85|2.66 (앞|뒤).
- 해석: 모두 같은 방향 = 모두가 아는 늙은 추세. 새 흐름은 언제나 낡은 큰 흐름을 거슬러 시작함. 주봉을 따르는 엘더식 필터는 오히려 손해(0.50).
- 그래서 크기를 거꾸로: 모두 같음 ½ · 하나만 같음 1 · 모두 반대 1.5배 → 샤프 1.04 → 1.36, 낙폭 −19% → −13%. 일봉·주봉 정의 5가지로 바꿔도 모두 개선(1.16~1.36).
- 평균 노출이 0.72배로 줄어서 같은 수익을 원하면 배율을 올림: 지정가 기준 배율 1.5 → 연 +31%·낙폭 −17%, 2.0 → 연 +42%·낙폭 −22%.

**⑦ 차트 속 사람 심리 — 남는 건 '쏠림'과 '손절', 반대매매 심리는 안 통함** (일봉 2018~2026 + 공포·탐욕 지수)
- 쏠림·과소반응은 참: 하루 +2σ 급등 뒤 5일 +2.4%(60% 상승), −2σ 급락 뒤 −1.2% — 두 기간 모두, 추세 통제 후 t=3.8. 이 방식의 추세·호흡이 바로 이 심리를 따라감 (더해도 개선 없음, 상관 0.38).
- '공포에 사고 탐욕에 팔기'는 거짓: 극단 공포 뒤 20일 수익은 평소와 같음(+1.7%), 탐욕일수록 오히려 더 오름(최근 4년은 효과 사라짐).
- 처분 효과(평균단가 위·아래), 52주 고점 기준점: 추세를 빼면 효과 없음.
- 손절 사냥(베어트랩)만 역행이 통함 — 모두의 손절이 몰린 직전 저점.

**⑥ 가짜 전환에 속지 않는다 — 들어가기 전엔 못 가린다. 대신 '입장료'로 작게 낸다**
- 5년 전환 860번 중 74%가 가짜(평균 −0.6%, 2.4일 만에 끝), 26%가 진짜(평균 +2.6%, 8.4일). 가짜 손실 합계 −361% vs 진짜 이익 합계 +577%.
- 전환 순간 단서 12가지(기간 일치도·연속봉·거래량·변동 확대·고점/저점 돌파·일봉 흐름·BTC/ETH 동반·종가 위치·신호 세기·혼조·변동성·경로 곧음)를 다 합친 모델도 뒤 기간 구별력 AUC 0.54 (동전 수준).
- '확인되면 진입' 필터 5종(0.60~1.05), 분할 진입 6종(0.89~1.04) 모두 기준(1.04)보다 낫지 않음 — 가짜를 거르면 진짜의 앞부분도 같이 놓침.
- 그래서 속지 않는 법 = **가짜가 연달아 와도 계속 따라가기.** 연속 가짜 평균 4번, 10번 중 1번은 7~9번, 5년 최장 BTC 18번(그 코인 몫 −12.6%)·ETH 15번. 배지에 지금 연속 횟수를 표시.

**⑤ 상황마다 방법을 바꾼다 — 거짓. 바꾸는 건 '방법'이 아니라 '크기와 반응 속도'**
- 기존 7종(이평선·돈치안·MACD·RSI·볼린저·일목·슈퍼트렌드) + 자체 + 새 관점 4종, 15가지 대회에서 이 방식이 1등 (샤프 1.04, 2등 호흡 0.90, 기존 최고 MACD 0.66, RSI·볼린저 역추세 −1.2).
- 상승·하락·횡보 × 변동성 6가지 상황별 1등이 다음 기간엔 이어지지 않음 (앞·뒤 상관 −0.03). 매달 상황별 최고 방법으로 갈아타면 샤프 0.04~0.56 (그대로 유지 1.37).
- 이 방식은 이미 상황에 맞춰 연속적으로 변함: 변동성 커지면 크기 자동 축소, 호흡(4H 연속봉)이 새 흐름에 빨리 반응, 추세는 7~90일을 섞어 빠름·느림을 같이 봄.

**④ 모두가 아는 자리는 잘 안 온다 — 둥근 숫자는 거짓, '손절 자리'는 참**
- BTC 80,000·ETH 2,500 같은 둥근 숫자도 다른 가격대와 똑같이 93~96% 도달함.
- 진짜는 **모두가 손절을 걸어둔 직전 저점 아래를 쓸고 3봉 안에 되돌아오는 베어트랩** → 롱 (적중 58%, 앱과 합산 샤프 1.04 → 1.26). 반대(불트랩)는 안 통함. 설정에서 '베어트랩 추가'로 켬 (설정값을 바꾸면 약해지는 점은 주의).
""")

with tab_info.expander("△ 코인별 독립 분석 — BTC × 테더 도미넌스 · ETH × TOTAL2·3 · 강도별 흐름 (11-05)", expanded=False):
    if DOM:
        import dominance_live as DL
        st.caption(f"지금 ({DOM['date']}) · USDT.D {DOM['usdt_d']:.2f}% {DL.arrow(DOM['usdt_d_tr'])} · USDT 발행량 30일 {DOM['usdt_30']:+.1%} · BTC.D {DOM['btc_d']:.1f}% {DL.arrow(DOM['btc_d_tr'])} · ETH.D {DOM['eth_d']:.1f}%"
                   f" · TOTAL3(스테이블 제외) {DL.arrow(DOM['t3_tr'])} 30일 {DOM['t3_30']:+.0%} · 알트 비중 {DL.arrow(DOM['alt_tr'])} · ETH/알트 {DL.arrow(DOM['eva_tr'])} (화살표 = 20·50·100일 방향)")
    st.markdown("""
**같은 규칙, 각자의 데이터** — BTC와 ETH는 각자 가격으로 신호·크기·전환 가격·흐름 정렬을 따로 계산합니다.
- ETH 변동이 BTC의 1.33배 → 같은 금액이면 ETH 크기가 자동으로 작아짐. 일별 상관 0.71 (2016년 0.26 → 2026년 0.91로 점점 같이 움직임).
- 같은 시각 앱 방향이 같았던 시간 74%, 반대 25%.
- 코인마다 설정을 따로 골라 보니(18가지 중 앞 절반 1등) 뒤 절반에서 BTC 18위(0.62 vs 지금 0.95), ETH 13위(0.95 vs 1.11) → 따로 맞추면 과거에만 맞음. **규칙은 공유, 데이터는 독립**이 가장 좋았음.

**BTC × 테더 도미넌스(USDT.D, 2020~)**
- USDT.D 방향은 BTC 자기 추세와 79% 같음(상관 0.77) — BTC 가격이 분모에 들어 있어 거의 같은 정보.
- 'USDT.D가 30일 오르면(공포) 다음 30일 BTC가 더 오름' 경향(t=3.0)은 앞 절반에만 있고 뒤 절반엔 없음. USDT 발행 속도는 관계없음.
- 규칙 4가지(USDT.D 반대로 매매, 발행 속도로 매매, 어긋나면 ½ 두 가지) 모두 기각.

**ETH × 알트 시장(TOTAL2·TOTAL3)**
- TOTAL3 방향도 ETH 자기 추세와 79% 같음, 앞서거나 뒤서지 않음(같은 날 함께 움직임).
- 규칙 7가지(TOTAL3·TOTAL2 추세대로, 어긋나면 ½, 알트 비중, ETH/알트 강약, 스테이블 제외) 모두 기각 — 가장 나은 'TOTAL2와 어긋나면 ½'도 +0.08로 기준 미달.
- ETH는 최근 1년 앱 성적이 마이너스(샤프 −0.43, 코인베이스 기준)였고 알트 지표로 걸러도 나아지지 않음.

**강도별 흐름 (7일 변화 ÷ 지난 1년 보통 크기 = σ, 5단계)**

| 테더 도미 7일 | 시간 | 그 주 BTC / ETH | 다음 30일 BTC / ETH (오른 비율) | 다음 주 흔들림 |
|---|---|---|---|---|
| 강한 하락 (≤ −1.5σ) | 5% | +17% / +20% | +7.5% (68%) / +11.3% (63%) | 보통 |
| 하락 | 22% | +8% / +11% | +4.0% / +6.0% | 보통 |
| 보합 | 47% | +1% / +1% | +4.4% / +5.8% | 보통 |
| 상승 | 20% | −6% / −8% | +4.5% / +3.3% | 보통 |
| 강한 상승 (≥ +1.5σ) | 6% | −14% / −17% | −0.4% (47%) / −2.1% (39%) | **1.4배** |

| TOTAL3 7일 (2021-05~) | 그 주 ETH / BTC | 다음 30일 ETH / BTC (오른 비율) |
|---|---|---|
| 강한 하락 | −18% / −13% | −3.7% (38%) / −0.3% (52%) |
| 보합 | 0% / 0% | +2.5% / +2.2% |
| 강한 상승 | +16% / +12% | +2.0% / +2.2% |

- **같은 주**: 테더 도미와 코인은 거울처럼 반대, TOTAL3와 코인은 같은 방향. ETH가 BTC보다 1.15~1.4배 크게 움직임 (TOTAL3 1% → ETH 0.93% · BTC 0.67%).
- **다음 주**: 강도 5단계 모두 평소와 차이 없음 → 예측 안 됨.
- **다음 30일**: 센 주간의 방향이 조금 더 이어짐 (테더 도미 강한 하락 → 더 오름, 강한 상승 → 덜 오름, 알트 강한 하락 → 약함, 앞·뒤 절반 모두). 단 이것을 규칙(센 주간 뒤 30일 반대 포지션 ½)으로 만들면 BTC +0.01·ETH +0.05로 개선 없음 — 앱의 추세가 이미 같은 성질을 잡고 있음.
- **관찰 중**: 'TOTAL3 강한 주간 뒤 30일 반대 ½'이 BTC에서 +0.25 (우연 범위 밖)였지만 최근 1년은 나빠졌고 원래 대상인 ETH에선 −0.07 → 채택 안 함.
- **둘이 따로 놀 때**: 테더 도미만 오르고 TOTAL3는 버티는 주 → 다음 주 BTC −1.5%·ETH −2.2% (앞·뒤 절반 같은 방향), 단 겹치지 않는 표본 13주라 참고만.

→ 두 지표는 **카드 아래 참고 줄**로만 표시 (매매·크기엔 안 씀).
""")

with tab_info.expander("△ 거시 → 세부 → 경우의 수 (BTC 11년 · ETH 10년, 11-05)", expanded=False):
    for _n, _m in MAC.items():
        if _m:
            arw = lambda x: "▲" if x > 0 else ("▼" if x < 0 else "―")
            st.caption(f"{_n} 거시 {_m['label']} (합의 {_m['mval']:+.2f}) · " + " · ".join(f"{k} {arw(v)}" for k, v in _m["parts"].items())
                       + f" · 200일선 {_m['s200']:,.0f} (지금 {_m['dist200']:+.0%}) · 1년 고점 대비 {_m['dd1y']:+.0%} · 기준 {_m['date']} 마감")
    st.markdown("""
**1. 거시 방향은 판단할 수 있지만 늘 늦다 (불확정성)**
- 6가지 거시 정의를 BTC 11년에 시험: 거시 상승장일 때 90일 뒤 평균 +14~21%, 하락장일 때 −2~+5%. 차이는 있지만 **방향 적중 57~63%로 '그냥 늘 롱'(59%)과 비슷**하고, 뒤 절반에선 차이가 줄어듦.
- 사이클 고점(2017-12·2021-11·2025-10)·바닥(2018-12·2022-11)을 알아채는 데: 가장 빠른 200일선 위/아래도 고점 뒤 평균 32일(이미 −15~−65%), 대신 1년에 6.8번 뒤집힘. 헛신호를 줄인 200일선 기울기는 연 1.6번이지만 평균 112일 늦음. **빨리 알면 헛신호, 확실하면 늦음** — 둘 다 가질 수 없음.

**2. 세부(4시간)는 거시와 상관없이 양쪽에서 번다**
- 지금 앱을 거시 상태 × 롱·숏 6칸으로 쪼개면 BTC·ETH 모두 6칸 전부 플러스 (상승장 속 숏 샤프 +0.8~1.1, 하락장 속 롱 +0.7~2.1).
- 그래서 '거시와 같은 방향만', '반대는 절반', '같은 쪽 1.5배', '중립이면 절반' × 거시 정의 3가지 = 12가지 모두 기각 (가장 좋은 것도 +0.07, 우연 범위).
- 4시간 추세는 이미 거시를 품고 있음: 큰 흐름이 이어지면 같은 방향으로 오래 머물고, 큰 흐름 안의 반대 파도(상승장 속 급락, 하락장 속 반등)도 따로 먹음.

**3. 경우의 수 — 다음 1주는 5가지 중 하나 (변동성 기준, 11년 빈도)**

| 다음 1주 | 빈도 | 그때 지금 앱의 1주 손익 (배율 1) |
|---|---|---|
| 곧장 상승 | 약 22% | **+2.5%** |
| 눌림 후 상승 | 약 2% | +1.3% |
| 횡보 | **약 58%** | −0.4% |
| 반등 후 하락 | 약 2% | +0.6% |
| 곧장 하락 | 약 16% | +0.8% |

- 가장 흔한 횡보에서 조금 잃고, 드문 직진에서 크게 범 → 1주 기대값 약 +0.5%. **예측이 아니라 경우의 수에 대한 대응**으로 돈이 남.
- 거시·주봉·일봉·4시간·직진도·변동성·200일선 거리 7가지로 '어느 경우가 올지' 학습 → 뒤 5.5년에서 평소 비율보다 0.2~0.4% 나아짐(사실상 없음). 오를지 내릴지 구별 0.51~0.52, 횡보일지 구별 0.59.

**4. 예측이 되는 것과 안 되는 것**
- 안 됨: 다음 4시간·1주 방향 (0.49~0.52), 가짜 전환 구별 (0.54).
- 됨: 다음 하루 움직임 크기 (0.75 — 그래서 앱이 변동성에 맞춰 크기를 줄이고 늘림), 4주 안 주봉 흐름 전환 가능성 (0.66 — 카드의 '상태' 줄).

**5. 11년으로 다시 보니**
- 추세 추종의 힘이 시대가 갈수록 약해짐: BTC 4시간 기본 샤프 2015~2021년 2.31 → 2021~2026년 0.63. 시장이 성숙하면서 쉬운 추세가 줄어듦.
- 지난번 채택한 흐름 정렬 역가중은 처음 보는 2015~2021년에서 2.31 → 2.02로 오히려 나빴고, 최근 5년에서만 0.63 → 0.96으로 좋았음. 11년 전체 샤프는 비슷(1.95 vs 1.89), 최대 낙폭은 −21% → −14%로 줄어듦 → 기본으로 두되 '수익 개선'은 확실하지 않음.
""")

with tab_info.expander("△ 우주·물리 렌즈 17개 — 평행우주 검증 (11-05)", expanded=False):
    try:
        import cosmos_live as CL
        _ph, _pn = CL.moon(); st.caption(f"오늘 · 달 {_pn} (위상 {_ph:.2f}) · 2024-04-20 반감기 뒤 {CL.halving_days()}일 — 둘 다 판단에 쓰지 않음 (아래 ⑤·⑦)")
    except Exception:
        pass
    st.markdown("""
**새 검증법 '평행우주'** — 실제 BTC 성적을 수천 개의 가짜 우주와 비교: ① 포지션을 시간축에서 통째로 민 우주 1000개(롱 편향·매매 횟수는 그대로, 타이밍만 무작위) ② 매 봉 움직임 크기는 그대로 두고 방향만 무작위로 뒤집은 '거울 우주' 200개 ③ 시간을 거꾸로 돌린 우주 ④ ETH 쌍둥이 ⑤ 마지막 1년 ⑥ 설정값을 바꾼 이웃 우주. 실제가 가짜들의 상위 5% 밖이면 '우연'.

| 렌즈 | 관점 | BTC 5년 | 결과 |
|---|---|---|---|
| 현재 앱 (추세+호흡) | 기준 | 샤프 +0.87 · 가짜 우주 상위 1% | **통과** — 새 방식으로도 우연 아님 확인 |
| 오를 때 롱·내릴 때 숏 (5일 효율비 ≥ 0.3일 때) | 양자: 입자 | +1.15 · ETH +1.02 | **통과** — 단 뒤 절반 +0.29로 약해짐, 앱에 더하면 개선 +0.09로 기준(+0.10) 미달 |
| 횡보 때 박스 하단 롱·상단 숏 | 양자: 파동 | −0.21 · ETH −0.41 | 탈락 — 이걸 붙이면 위 규칙이 1.15 → 0.58로 나빠짐 |
| 수축 뒤 첫 이탈 따라가기 | 양자: 측정 붕괴 | −0.15 | 탈락 |
| 변동의 양으로 잰 시간(고유시간) 추세 | 상대성 | +0.31 | 탈락 (우연 범위) |
| 광속 근접 시 크기 축소 | 상대성: 로렌츠 인자 | −0.13 | 탈락 |
| 닮은 과거 궤적 다수결 | 혼돈: 로렌츠 아날로그 | −0.96 | 탈락 |
| 칼만 입자 추적 | 물리: 상태추정 | +0.16 | 탈락 |
| 티핑 포인트 조기경보(자기상관·분산 상승) | 열역학·생태학 | −0.03 · 전환 구별력 0.45~0.54 | 탈락 |
| BTC·ETH 상관 붕괴 시 ½ | 양자: 얽힘 | +0.13 | 탈락 (보정 후 우연 범위, 최근 1년 나빠짐) |
| 렌즈 합의만큼 키움 | 노자: 무위 | −0.02 | 탈락 |
| 최근 1년 잘 맞은 쪽에 가중 | 헤라클레이토스 | +0.51 | 탈락 (앱 단독보다 못함) |
| 횡보면 ½ | 상황 적용 | 5년 개선 +0.22, 앱 1.36→1.53 | 거울 우주(p=0.11)·이웃 설정(67%) 미통과, 11년 확인 때 처음 보는 6년(2015~2021)에서 나빠짐 → 탈락·옵션 삭제 |
| 달: 신월 롱·보름 숏 (11년 일봉) | 우주 | +0.18 (뒤 절반 −0.16) | 탈락 |
| 지구 자기장 폭풍 뒤 6일 | 우주 | 오히려 폭풍 뒤가 더 오름 | 탈락 |
| 태양 활동 / 계절(월) | 우주 | +0.36 / +0.19 (뒤 절반 무너짐) | 탈락 |
| 황금비 0.382·0.5·0.618·0.786 | 자연의 수 | 0.45·0.55·0.70과 똑같음 | 특별하지 않음 |

- **시간의 화살**: 가격을 거꾸로 돌리면 같은 앱 방법이 손실(BTC +1.13 → −0.59). 그런데 '선형 기억'(자기상관)은 0.006으로 정·역방향이 같음 → 앱이 먹는 것은 반복 패턴이 아니라 **되돌릴 수 없는 흐름**(사람들이 늦게 알아채고 따라붙는 과정).
- **되돌림 진입**: 어느 깊이(0.3~0.8)에서 추세 방향으로 들어가도 무작위보다 스윙 크기의 +5% 안팎 유리 — 추세가 이어지는 성질 때문이고 황금비 자리만의 힘은 없음.
- **반감기**: 세 번 모두 반감기 뒤 525~546일에 고점, 이후 약 1년 −53~−84%. 지금 929일째. 표본 3개 → 통계 검증 불가, 참고만.
""")

with tab_info.expander("△ 규칙 (한 번 읽어두기)", expanded=False):
    st.markdown("""
- **방향**: 추세(7·14·30·60·90일 수익 방향 평균) 50% + 호흡(같은 방향 4H 봉이 3~6개 이어지면 따라가기) 50%. 점수 ±0.15 안이면 관망.
- **크기**: 변동성이 크면 작게, 작으면 크게(코인 연변동성 40% 기준) × 배율. 표시된 금액이 '지금 들고 있어야 할 포지션'.
- **매매 순서**: ① 4H 마감 직후 앱 확인 → ② '지금 들고 있을 포지션'과 내 포지션이 다르면 맞춤 (진입 가격 = 그때 현재가, 지정가) → ③ 다음 마감까지는 '전환 가격'표만 보고 대기.
- **'판정' 글자 말고 '포지션 금액'을 따를 것**: 롱/숏 글자만 보고 크로스로 뒤집으면 5년 샤프 1.08 → 0.47~0.64, 방향 전환 연 92회 → 222회로 크게 나빠짐. 앱 금액은 작은 흔들림엔 그대로 있도록 계산돼 있음.
- **바꾸는 때**: 4H 봉 마감 때만. 앱 금액이 바뀌지 않았으면 그대로 둠 — 잦은 매매는 수수료로 수익을 깎음.
- **지지·저항**: 차트 참고용. "벽 앞에서 기다리기"는 5년 검증에서 수익을 거의 0으로 만들어서 판단에 쓰지 않음.
- **손절 = 전환 가격**: 따로 두지 않음 — 다음 마감가가 전환 가격을 넘으면 그때 정리. 2ATR·지지저항 손절은 검증에서 오히려 나빴음. 대신 크기 자체가 작게 잡혀 있음. 전환 가격은 마감 때마다 새로 계산됨.
- **레버리지**: 거래소 설정은 3배 격리면 충분. 실제 위험은 레버리지가 아니라 '명목 금액'이 정함.
- **롱·숏 모두**: 5년 검증에서 롱 부분 연 +11%, 숏 부분 연 +4%. 숏은 하락장에서 계좌를 지켜줌 (2022년 롱 −17% / 숏 +7% → 합계 −11%).
- **적중률의 진실**: 강한 신호도 다음 4시간~1주 방향 적중률은 48~54% (동전 수준). 돈이 되는 이유는 '맞을 때 크게, 틀릴 때 작게' — 추세가 길게 이어질 때 크게 먹고, 아니면 금방 방향이 바뀌어 작게 잃음.
- **주문은 지정가(Post-only)**: 수수료가 편도 0.08% → 약 0.03%로 줄어 5년 샤프 0.79 → 1.04. 검증한 개선안 중 BTC·ETH와 알트 22종 모두에서 확실히 좋아진 건 이것 하나.
- **바꾸지 않은 것**: 추세·호흡 일치 필터, 완충 확대, 숏 절반, 확신 가중 — BTC·ETH에선 좋아 보였지만 알트 22종에선 나빠져서(과최적 신호) 기각.
- **추가로 기각한 정보** (11-03): 시장 폭(다른 23개 코인 방향), 일봉 스윙 투표, BTC 선행, 머신러닝 메타 라벨(BTC·ETH 1.04→1.16이지만 알트 1.03→0.98), 코인베이스 프리미엄 — 크기 가중 적중률은 모두 50% 근처 그대로.
""")

with tab_info.expander("△ 검증 성적 (5년, 과장 없이)", expanded=False):
    st.markdown("""
| 방식 (BTC·ETH) | 연 수익 | 최대 낙폭 | 비고 |
|---|---|---|---|
| **이 앱 방식 (배율 1)** | **+18%** | **−19%** | 수수료 0.15%면 +11% / −26%, 펀딩비 연 10% 반영 시 +15% / −20% |
| **이 앱 방식 + 지정가 주문 (배율 1, 펀딩 반영)** | **+21%** | **−19%** | 샤프 1.04, 1년 수익 확률 82% · 배율 1.5면 +31% / −27% |
| **+ 흐름 정렬 역가중 (기본, 지정가·펀딩, 배율 1)** | **+20%** | **−11%** | 샤프 1.36, 1년 수익 확률 89% · 배율 1.5면 +31%/−17%, 2.0이면 +42%/−22% |
| 11년 재확인 (코인베이스 2015-07~, 지정가·펀딩) | — | — | 4H 기본 BTC 샤프 2.31 (2015~2021) → 0.63 (2021~) · 흐름 정렬 역가중 2.02 → 0.96 · 추세의 힘이 시대가 갈수록 약해짐, 역가중은 최근 시대에서만 보탬 |
| 스윙 롱만 (같은 5년) | −3% | −58% | 최근 5년 약함 |
| 앱 + 베어트랩 (5년, 같은 크기 합산) | +27% | −19% | 샤프 1.04 → 1.26, 그러나 뒤 절반은 1.25 → 1.25 (최근엔 보탬 없음), 설정을 바꾸면 약해짐 (실험 옵션) |
| 포스터 반전 패턴 전체 (쌍봉·H&S·쐐기·원형·하모닉) | −12% | −55% | 샤프 −0.69 — 4H에서 포스터 방향대로 매매하면 손실 |
| 캔들 패턴 전체 (약 30종) | −42% | −96% | 샤프 −1.46 |
| 두 달 모양 반반 (2023-07~ 확인 구간) | +40% | −19% | 샤프 1.47 → 1.72, BTC 1.15 → 1.35 / ETH 1.45 → 1.42 · 2025년 약함 (실험 옵션) |
| 이 앱 방식 (배율 1.5) | 약 +27% | 약 −28% | 권장 |
| 지지저항 벽 앞 대기 추가 | +1% | −19% | 버림 |
| 1회 2% 손실 한도 + 2ATR 손절 | +40% | −61% | 낙폭 너무 큼, 최장 17연패 |
| 1회 2% + 지지저항 뒤 손절 | +59% | −70% | 수수료 0.15%면 BTC 연 +3%, 낙폭 −75% |
| 150배 · 증거금 2% | 파산 | — | 0.21% 역행에 청산, 청산율 77~94% |
""")
    st.caption("한계: 펀딩비는 맨 위 줄 비고만 반영, 미래에도 같다는 보장 없음, 하루 1% 복리 수준과는 거리가 멂. 소액일 때는 실제 주문 전 일지에 모의로 먼저 기록 권장.")

# 매매 탭 맨 위: 오늘 한 줄
if SUMM:
    _todo = [x for x in SUMM if x["kind"] not in ("유지", "관망", "보류")]
    _hold = [x["nm"] for x in SUMM if x["kind"] == "보류"]
    _bits = []
    for x in SUMM:
        if x["has"] and x["pnl"] is not None:
            _bits.append(f"{x['nm']} {x['side']} <b style='color:{'#15803d' if x['pnl'] >= 0 else '#b91c1c'}'>{x['pnl']:+.1%}</b>")
        elif x["has"]: _bits.append(f"{x['nm']} {x['side']} 새로 시작")
        else: _bits.append(f"{x['nm']} 관망")
    _head = ((f"<b style='color:#b91c1c'>{'저장값 확인 전' if st.session_state.get('_nf') else '자료 실패'} → {'·'.join(_hold)} 주문 보류</b> · ") if _hold else "") + (("<b>할 일 있음</b> · " + " · ".join(f"{x['nm']} {KNAME.get(x['kind'], x['kind'])}" for x in _todo)) if _todo else ("나머지는 할 일 없음" if _hold else "<b>지금 할 일 없음</b> · 들고 기다리면 됩니다"))
    top_box.markdown(f'<div style="padding:9px 12px;border-radius:10px;background:{"#fde8e8" if _hold else ("#fff7e6" if _todo else "#f1f7f3")};border:1px solid {"#f5b5b5" if _hold else ("#f3d29b" if _todo else "#cfe5d7")};'
                     f'font-size:0.92rem;color:#1f2937;margin-bottom:10px">{_head} │ {" · ".join(_bits)} │ 다음 확인 {SUMM[0]["next"]:%H:%M}</div>', unsafe_allow_html=True)
    _sd = {x["nm"]: x["side"] for x in SUMM if x["kind"] != "보류"}
    try:                                                                # 12-24: 지금 국면 카드 (안내 전용 — 방향·수량은 아래 카드, 근거는 근거 탭 '상황별 운용법'·'방향이 엇갈릴 때')
        import style_live as SYv
        _fxs = {n_: funding_24h(s_) for s_, n_ in COINS.items()}
        _cd = [SYv.short(n_, _sd.get(n_), rows[s_][1]["style_rg"], _fxs[n_] is not None and _fxs[n_] <= SYv.FUND_X[s_]) for s_, n_ in COINS.items() if s_ in rows and rows[s_][1].get("style_rg")]
        if _cd: top_box.markdown("△ 지금 국면 │ " + " │ ".join(_cd))
    except Exception as e_:
        top_box.caption(f"국면 안내 계산 오류: {e_}")
    _eqt = float(st.session_state.POS.get("eq_ts") or 0.0); _eqd = (_time.time() - _eqt) / 86400
    if _eqt <= 0 or _eqd >= 7:                                         # 12-14: 자본을 안 고치면 크기가 안 불어남 (1년 안 고침 +95% vs 매주 +135%, research/compound_freq.py)
        top_box.caption(("△ 자본을 확인한 기록이 없습니다" if _eqt <= 0 else f"△ 자본을 {_eqd:.0f}일째 안 고쳤습니다") + " — 화면 맨 위(탭 위) 접힌 '△ 설정'을 눌러 펼치고 '선물 계좌 자본'에 지금 비트겟 총자산 → '자본 적용' (매주 고치면 연 +135%, 1년 안 고치면 +95%)")


@st.cache_data(ttl=600, show_spinner="수익판 계산 중…")
def load_pos(sym, last_time, flags, dz=0.0):
    """dz > 0 = 후보 '중립 구간' 그림자 기록용 (12-18). 매매 카드는 쓰지 않음."""
    import score_live as SC
    df = data.drop_unclosed(data.fetch_candles(sym, "4H", 1600), "4H")
    try:
        fl = load_flow(_slot4())
        ser = fl[COINS[sym]]["series"] if (fl and flags[2]) else None
    except Exception:
        ser = None
    try:
        exz = load_onchain()[COINS[sym]]["series"] if flags[4] else None
    except Exception:
        exz = None
    return SC.positions(df, ser, *flags[:4], ex=exz, dz=dz) if dz else SC.positions(df, ser, *flags[:4], ex=exz)


_hl = {s_: data.HOLES.get((s_, "4H"), 0) for s_ in COINS} if hasattr(data, "HOLES") else {}
if any(_hl.values()): top_box.warning("4시간 시세에 빠진 봉이 있습니다 (" + " · ".join(f"{COINS[s_]} {n_}곳" for s_, n_ in _hl.items() if n_) + ") — 수량이 틀릴 수 있으니 몇 분 뒤 새로고침하세요.")
@st.cache_data(ttl=300, show_spinner="내 실전 손익 계산 중…")
def my_trades(sym, log_js, now_js, now_ts, last, fee):
    import pnl_live as PL
    lg = json.loads(log_js); t0 = float(lg[0]["t"]) if lg else float(now_ts); fd = PL.funding(sym, t0) if t0 > 0 else []
    memo = {}
    def px(t):
        k = int(t // 60)
        if k not in memo: memo[k] = PL.price_at(sym, t)
        return memo[k]
    return PL.trades(lg, json.loads(now_js), now_ts, last, fd or [], px, fee), fd is not None, t0


MYT = None
if not st.session_state.get("_nf"):
    try:                                                                # 12-29: 내 실전 손익 — 입력한 평단·수량 기록으로 계산 (수수료·펀딩비 포함)
        import pnl_live as PLv
        _fee = 2e-4 if MAKER else 6e-4; MYT = {}
        for s_, n_ in COINS.items():
            if s_ not in rows: continue
            _l1 = [{k_: x_.get(k_) for k_ in ("t", "from", "to", "px")} for x_ in (st.session_state.POS.get("log") or []) if isinstance(x_, dict) and x_.get("s") == s_ and not x_.get("del")]
            _lp = live_px(s_); _lp = float(_lp[0]) if _lp else float(rows[s_][1]["close"])
            MYT[n_] = my_trades(s_, json.dumps(_l1), json.dumps(st.session_state.POS.get(s_) or {}), float(st.session_state.POS.get("ts") or 0), _lp, _fee)
        _all = [x_ for v_ in MYT.values() for x_ in v_[0]]
        if _all:
            _sm = PLv.summary(_all); _t0 = min(v_[2] for v_ in MYT.values() if v_[0])
            top_box.markdown(f"△ 내 손익 ({pd.Timestamp(_t0, unit='s', tz='UTC').tz_convert('Asia/Seoul'):%m-%d}부터) │ 번 돈 {_sm['gain']:+,.2f} │ 잃은 돈 {_sm['loss']:+,.2f} │ **순손익 {_sm['net']:+,.2f} USDT** (수수료·펀딩비 뺀 값)")
    except Exception as e_:
        MYT = None; top_box.caption(f"내 손익 계산 오류: {type(e_).__name__} — 매매에는 영향 없음")
with tab_gain:
    st.markdown("**△ 내 실전 손익 — 입력한 평단·수량으로 계산**")
    _all = [x_ for v_ in (MYT or {}).values() for x_ in v_[0]]
    if not _all:
        st.caption("맨 위 안내대로 포지션을 비트겟과 맞추면 나옵니다." if st.session_state.get("_nf") else "아직 기록이 없습니다 — '내 실전 포지션'을 적용하거나 '카드대로 체결함'을 누르면 쌓입니다.")
    else:
        _tb = [{"": n_, **{k_: z_[v2_] for k_, v2_ in (("번 돈", "gain"), ("잃은 돈", "loss"), ("순손익", "net"), ("그중 수수료", "fee"), ("그중 펀딩비", "fund"))}, "이긴 거래": f"{z_['w']} / {z_['n']}"}
               for n_, z_ in [(k_, PLv.summary(v_[0])) for k_, v_ in MYT.items() if v_[0]] + [(d_, PLv.summary([x_ for x_ in _all if x_["dir"] == d_])) for d_ in ("롱", "숏") if any(x_["dir"] == d_ for x_ in _all)] + [("합계", PLv.summary(_all))]]
        for r_ in _tb: r_["그중 수수료"] = -r_["그중 수수료"]
        st.dataframe(pd.DataFrame(_tb).style.format({k_: "{:+,.2f}" for k_ in ("번 돈", "잃은 돈", "순손익", "그중 수수료", "그중 펀딩비")}), hide_index=True, width="stretch")
        _sm = PLv.summary(_all); _nl = _sm["n"] - _sm["w"]; _po = (_sm["gain"] / _sm["w"]) / (-_sm["loss"] / _nl) if _sm["w"] and _nl and _sm["loss"] < 0 else None; _op = sum(x_["open"] for x_ in _all)
        st.caption(f"단위 USDT · 거래 {_sm['n']}번" + (f" (들고 있는 {_op}번은 지금 가격으로 평가)" if _op else "") + f" · 승률 {_sm['w'] / _sm['n']:.0%}" + (f" · 손익비 {_po:.1f}배" if _po else "")
                   + " · 이 방식은 열 번에 세 번쯤만 이겨서 **승률보다 손익비**(2.3배 위)를 봐야 함"
                   + (f" · 아직 {_sm['n']}번이라 판단하기 이름 (30번부터 참고)" if _sm["n"] < 30 else ""))
        st.caption(f"수수료 {_fee:.2%} · 펀딩비는 비트겟 실제 정산 · 닫은 가격을 안 적으면 '적용' 누른 때의 시세로 계산" + ("" if all(v_[1] for v_ in MYT.values()) else " · **펀딩비를 못 받아 빠져 있음**"))
    st.divider()

ETHX = None
if not SWING:
    try:                                                                # 12-29: ETH 비교 한 줄 (안내 전용 — 주문은 카드대로)
        import eth_live as EL
        _es = {n_: s_ for s_, n_ in COINS.items()}
        if all(_es.get(n_) in rows for n_ in ("BTC", "ETH")):
            _fl = (MTF, WAVE, FLOW, TRAIL, EXCH); _pe, _pb = (load_pos(_es[n_], str(rows[_es[n_]][0].index[-1]), _fl).p for n_ in ("ETH", "BTC"))
            _de, _db = (rows[_es[n_]][0] for n_ in ("ETH", "BTC")); _de, _db = _de.loc[_de.index.isin(_pe.index)], _db.loc[_db.index.isin(_pb.index)]
            _pe, _pb = _pe.reindex(_de.index), _pb.reindex(_db.index); _pm = EL.mix(_de, _pe, _db, _pb); ETHX = EL.track(_de, _pe, _pm)
            _w = lambda x: "쉼" if abs(x) < 0.005 else f"{'롱' if x > 0 else '숏'} {abs(x):.0%}"
            ethx_box.markdown(f"**비교 기록** (12-29부터 {ETHX['days']}일, 배율 1): 지금 앱 {ETHX['card']:+.1%} │ BTC 섞기 {ETHX['mix']:+.1%}")
            top_box.markdown(f"△ ETH 비교 │ 지금 앱 {_w(float(_pe.iloc[-1]))} │ BTC 신호 절반 섞으면 {_w(float(_pm.iloc[-1]))} (시험) │ 24시간 예상 폭 ±{EL.har24(_de, 'ETH'):.1%}")
    except Exception as e_:
        top_box.caption(f"ETH 비교 계산 오류: {type(e_).__name__} — 매매에는 영향 없음")


@st.cache_data(ttl=3600, show_spinner=False)
def krw_rate():
    import requests
    try:
        return float(requests.get("https://api.upbit.com/v1/ticker", params={"markets": "KRW-USDT"}, timeout=10).json()[0]["trade_price"])
    except Exception:
        return 1400.0


def _sim(P, t, cap, mon, m):
    """score_live 판마다 시작 시각을 받는 방식이 달라(시간대 있음/없음) 둘 다 시도."""
    import score_live as SC
    try:
        return SC.simulate(P, t, cap, mon, m)
    except (TypeError, ValueError):
        return SC.simulate(P, pd.Timestamp(t).tz_convert("UTC").tz_localize(None), cap, mon, m)


with tab_gain:
    # ── △ 실전 검증판 (12-13): 같은 기간 앱 기록과 실제 계좌를 나란히 → 최대 배율 6 판정 (입력칸은 계산이 실패해도 그려지게 try 밖) ──
    VF_M = 3.0                                             # 검증 기간 규칙 배율 (최대 3) — 지금 배율로 다시 계산하면 6으로 올린 뒤 판정이 뒤집힘
    st.markdown("**△ 실전 검증판 — 최대 배율 4로 올려도 되나** (60일 이상 · 실전이 같은 기간 앱 기록(배율 3)의 70% 이상)")
    _v = st.columns(4)
    _now_k = pd.Timestamp.now(tz="Asia/Seoul"); _today_d = _now_k.date(); _vmin = (_now_k - pd.Timedelta(days=170)).date()
    if st.session_state.get("vf_sd") and st.session_state["vf_sd"] < _vmin: st.session_state["vf_sd"] = _vmin
    if st.session_state.get("vf_sd") and st.session_state["vf_sd"] > _today_d: st.session_state["vf_sd"] = _today_d
    vf_sd = _v[0].date_input("실전 시작일", min_value=_vmin, max_value=_today_d, key="vf_sd")
    vf_sc = _v[1].number_input("그날 자본 (USDT)", 1.0, 10_000_000.0, step=10.0, key="vf_sc")
    vf_nd = _v[2].number_input("그 뒤 입금−출금 (USDT)", -10_000_000.0, 10_000_000.0, step=10.0, key="vf_nd", help="출금은 빼서 넣기 (예: 500 넣고 200 뺐으면 300)")
    vf_now = _v[3].number_input("지금 비트겟 총자산 (USDT)", 0.0, 10_000_000.0, step=10.0, key="vf_now", help="미실현 손익 포함 총자산. 0이면 △ 설정의 '선물 계좌 자본'을 씀")
    _vfn = {"sd": str(vf_sd), "sc": float(vf_sc), "nd": float(vf_nd), "now": float(vf_now)}
    if st.session_state.POS.get("vf") != _vfn and not st.session_state.get("_nf"): st.session_state.POS = _pos_save({**st.session_state.POS, "vf": _vfn})
    try:
        import score_live as SC
        _flags = (MTF, WAVE, FLOW, TRAIL, EXCH)
        P_ = {COINS[s_]: load_pos(s_, str(rows[s_][0].index[-1]), _flags) for s_ in COINS if s_ in rows}
        _cv, _ = _sim(P_, pd.Timestamp(vf_sd).tz_localize("Asia/Seoul").tz_convert("UTC"), float(vf_sc), 0.0, VF_M) if len(P_) == 2 else (pd.Series(dtype=float), None)   # 한 코인 시세가 실패하면 판정 보류
        _days = (_today_d - vf_sd).days
        if _cv.empty or _days < 1:
            st.caption("시작일이 오늘이라 아직 비교할 기간이 없습니다 — 하루 이상 지나면 나옵니다.")
        else:
            _live_now = float(vf_now) if vf_now > 0 else float(equity)
            _r_live = (_live_now - vf_sc - vf_nd) / max(vf_sc + 0.5 * vf_nd, 0.1 * vf_sc)
            _r_app = float(_cv.iloc[-1]) / float(vf_sc) - 1
            _ratio = _r_live / _r_app if _r_app > 0 else None
            _ok = _r_app > 0 and _r_live > 0 and (_ratio >= 0.7 or _r_live - _r_app >= -0.03)
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("지난 날", f"{_days}일", f"판정까지 {max(60 - _days, 0)}일", delta_color="off")
            w2.metric("실전 수익률", f"{_r_live:+.1%}", f"{_live_now - vf_sc - vf_nd:+,.1f} USDT", delta_color="off")
            w3.metric("같은 기간 앱 기록", f"{_r_app:+.1%}", f"배율 {VF_M:g} · 지정가", delta_color="off")
            w4.metric("따라온 비율", "—" if _ratio is None else f"{_ratio:.0%}", f"실전 − 앱 {(_r_live - _r_app) * 100:+.1f}%p", delta_color="off")
            _mx = float(st.session_state.get("mmax", 3.0)) if bmode.startswith("자동") else None
            if _days < 60:
                _vd = f"검증 중 ({_days}/60일)" + ("" if _ratio is None else f" · 지금까지 {_ratio:.0%} ({'기준 안' if _ok else '기준 밖'})") + " → 판정 전이라 최대 배율 3 유지"
            elif _r_app <= 0:
                _vd = "앱 기록도 손실 구간 → 올릴 근거 없음, 최대 배율 3 유지 (앱이 다시 이익일 때 판정)"
            elif _ok:
                _vd = "통과 → △ 설정에서 최대 배율 4로 올려도 됨 (체결을 잘 따라왔다는 뜻이지, 앞으로의 수익을 보장하는 판정은 아님)" if (_mx is None or _mx < 4) else f"통과 · 이미 최대 {_mx:g}" + (" (4로 60일 확인한 뒤에만 권장)" if _mx > 4 else "")
            else:
                _vd = "미달 → 최대 배율 3 유지 · 차이 원인 확인: 시장가 체결 · 마감 뒤 늦은 체결 · 카드와 다른 수량 · 입금 입력 누락"
            st.markdown(f"<div style='padding:8px 12px;border-radius:10px;background:{'#f1f7f3' if _vd.startswith('통과') else '#f8fafc'};border:1px solid #e5e7eb;font-size:0.92rem;margin-bottom:6px'><b>{_vd}</b></div>", unsafe_allow_html=True)
            st.caption("같은 기간·같은 시장이라 시장 운은 빠지고 '체결 차이'(수수료·늦음·수량)만 남아 두 달이면 판단 가능 — 앞으로 시장 우위가 약해지는지는 이걸로 알 수 없음. "
                       f"앱 기록 = 시작일 자본으로 카드대로(배율 {VF_M:g}·지정가·소수점 수량, 30% 허용 폭·¼ 바닥은 빼고 계산). 중간 입금은 수익에서 빼고 기간 절반만 반영. 앱 수익이 작을 땐 실전도 이익이고 차이 −3%p 안이면 기준 안. 낙폭으로 배율이 3보다 낮았던 기간이 길면 실전이 낮게 나옴.")
        # ── △ 기준 점검판 (12-16 v2): 앱 기록(배율 3)을 11년 분포와 비교 → 정상·주의·점검·경고 4단계 + 손익 흔들림 · 정기 재검증일 · 마지막 변경
        #    단계 기준은 research/gov_alarm*.py: 우위가 그대로인 세계의 오경보와 우위가 사라진 세계의 감지 시간으로 정함
        try:
            with open(STATE / "health_ref.json", encoding="utf-8") as _fh:
                _HR = json.load(_fh)
        except Exception:
            _HR = None
        try:
            with open(STATE / "changes.json", encoding="utf-8") as _fh:
                _CHG = [c_ for c_ in json.load(_fh) if isinstance(c_, dict)]
        except Exception:
            _CHG = []
        try:
            if _HR and len(P_) == 2:
                _nu = pd.Timestamp.now(tz="UTC")
                P_h = {COINS[s_]: load_pos(s_, str(rows[s_][0].index[-1]), (MTF, WAVE, False, TRAIL, EXCH)) for s_ in COINS if s_ in rows}   # 기준값(11년)이 흐름 주머니를 뺀 값이라 같게 맞춤
                _cvh, _ = _sim(P_h, _nu - pd.Timedelta(days=250), 10000.0, 0.0, 3.0)
                st.markdown("**△ 기준 점검판 — 앱 판단 기준을 계속 쓸지** (앱 기록 · 배율 3 · 지정가 ↔ 2016~2026 같은 길이 구간)")
                _cd = _cvh.resample("1D").last().dropna() if not _cvh.empty else _cvh
                if len(_cd) < 95:
                    st.caption("시세 자료가 90일보다 짧아 아직 판정하지 않습니다.")
                else:
                    def _win(days):
                        if (_cd.index[-1] - _cd.index[0]).days < days: return None
                        return float(_cd.iloc[-1] / _cd[_cd.index <= _cd.index[-1] - pd.Timedelta(days=days)].iloc[-1] - 1)

                    def _where(r, q):
                        for k, lab in (("p2.5", "하위 2.5% 안"), ("p5", "하위 5% 안"), ("p10", "하위 10% 안"), ("p25", "하위 25% 안"), ("p50", "중간 아래"), ("p75", "중간 위"), ("p90", "상위 25% 안")):
                            if r <= q[k]: return lab
                        return "상위 10% 안"
                    _r90, _r180 = _win(90), _win(180)
                    _c90 = _cd[_cd.index > _cd.index[-1] - pd.Timedelta(days=90)]; _d90 = float((_c90 / _c90.cummax() - 1).min())
                    _v30 = float(np.log(_cd).diff().iloc[-30:].std() * np.sqrt(365))
                    _q90, _q180, _qd, _qv = _HR["w90"]["ret"], _HR["w180"]["ret"], _HR["w90"]["dd"], _HR.get("vol30", {})
                    h1, h2, h3, h4 = st.columns(4)
                    h1.metric("최근 90일", f"{_r90:+.1%}", f"11년 중 {_where(_r90, _q90)}", delta_color="off")
                    h2.metric("최근 180일", "—" if _r180 is None else f"{_r180:+.1%}", "자료 부족" if _r180 is None else f"11년 중 {_where(_r180, _q180)}", delta_color="off")
                    h3.metric("90일 안 최대 낙폭", f"{_d90:.0%}", f"11년 하위 5% {_qd['p5']:.0%}", delta_color="off")
                    h4.metric("30일 손익 흔들림", f"{_v30:.0%}", (f"11년 중앙 {_qv['p50']:.0%} · 상위 10% {_qv['p90']:.0%}" if _qv else "연환산"), delta_color="off")
                    if _r180 is not None and _r180 <= -0.20:
                        _hv, _hc = "경고 — 반년 −20% 아래 (11년 중 2022년에만). 최대 배율을 3으로 되돌리고 재검증 결과가 나올 때까지 올리지 않음 · 기준 변경도 재검증 통과 뒤에만", "#fdf2f2"
                    elif _r90 <= _q90["p2.5"] and _r180 is not None and _r180 <= _q180["p10"]:
                        _hv, _hc = "점검 — 정기 재검증을 앞당김 (11년 중 4개 해에 있었음 · 기준은 재검증 통과 대안이 있을 때만 바꿈)", "#fff7ed"
                    elif _r90 <= _q90["p10"] or _d90 <= _qd["p5"]:
                        _hv, _hc = (f"주의 — 매년 한 번쯤 오는 부진 (11년 모든 해에 있었음) · 할 일 없음 · 과거 이런 90일 뒤 180일 중앙 {_HR['w90']['after_bad10_med180']:+.0%} (플러스 {_HR['w90']['after_bad10_pos180']:.0%})"), "#fffbeb"
                    else:
                        _hv, _hc = "정상 — 11년 범위 안 · 기준 그대로", "#f1f7f3"
                    if _qv and _v30 >= _qv["p97.5"]:
                        _hv += f" │ 손익 흔들림 11년 상위 2.5% ({_v30:.0%}) — 낙폭 바닥 규칙이 배율을 낮추는지 확인"
                    elif _qv and _v30 >= _qv["p90"]:
                        _hv += f" │ 손익 흔들림 큼 (11년 상위 10%)"
                    st.markdown(f"<div style='padding:8px 12px;border-radius:10px;background:{_hc};border:1px solid #e5e7eb;font-size:0.92rem;margin-bottom:6px'><b>{_hv}</b></div>", unsafe_allow_html=True)
                    _td = pd.Timestamp.now(tz="Asia/Seoul").normalize().tz_localize(None)
                    _nq = min(pd.Timestamp(y_, m_, 1) for y_ in (_td.year, _td.year + 1) for m_ in (3, 6, 9, 12) if pd.Timestamp(y_, m_, 1) >= _td)
                    _lc = max((c_ for c_ in _CHG if c_.get("kind") == "변경"), key=lambda c_: c_.get("date", ""), default=None)
                    _T = _HR.get("trades", {})
                    st.caption(f"다음 정기 재검증 {_nq:%Y-%m-%d} (정기일 3·6·9·12월 1일)"
                               + (f" · 마지막 설정 변경 {str(_lc.get('date', ''))[5:]} ({_lc.get('what', '')}: {_lc.get('before', '')} → {_lc.get('after', '')}) — 앱 기록은 지금 설정으로 과거까지 다시 계산한 값" if _lc else "")
                               + " · 단계 기준: 주의 = 90일 11년 하위 10% 또는 낙폭 하위 5% / 점검 = 90일 하위 2.5% 그리고 180일 하위 10% (우위가 그대로여도 1년에 37% 확률로 뜸, 우위가 사라지면 중앙 3.4달 만에 뜸) / 경고 = 180일 −20% 아래 (오경보 1년에 21%, 우위가 사라지면 중앙 4.9달)"
                               + (f" · 11년 거래 {_T['n']:,}번: 승률 {_T['win']:.0%} · 평균 이익 {_T['avg_w']:+.1%} / 손실 {_T['avg_l']:+.1%} (손익비 {_T['payoff']:.1f}배)" if _T else "") + f" · 기준값: {_HR.get('source', '')}")

                # ── △ 후보 그림자 기록 (12-18): 채택 기준을 못 넘은 후보를 실매매 없이 지금 앱과 나란히 기록 → 정기 재검증 때 '처음 보는 자료'로 판정
            _CAND = [("중립 구간 — 추세·호흡 점수 |d| < 0.15면 쉼", 0.15, "2026-12-18")]
            for _cn, _dz, _since in _CAND:
                try:
                    P_c = {COINS[s_]: load_pos(s_, str(rows[s_][0].index[-1]), (MTF, WAVE, FLOW, TRAIL, EXCH), _dz) for s_ in COINS if s_ in rows}
                    _seg = []
                    for _lab, _t0 in (("최근 90일", _nu - pd.Timedelta(days=90)), (f"{_since[5:]} 이후 (처음 보는 자료)", pd.Timestamp(_since, tz="Asia/Seoul").tz_convert("UTC"))):
                        _a, _ = _sim(P_, _t0, 10000.0, 0.0, 3.0); _b, _ = _sim(P_c, _t0, 10000.0, 0.0, 3.0)
                        if _a.empty or _b.empty or len(_a) < 2:
                            _seg.append(f"{_lab}: 자료 쌓는 중"); continue
                        _seg.append(f"{_lab}: 지금 앱 {float(_a.iloc[-1]) / 10000 - 1:+.1%} · 후보 {float(_b.iloc[-1]) / 10000 - 1:+.1%}")
                    st.caption(f"후보 그림자 기록 (실매매 안 함 · 배율 3) — {_cn}: " + " │ ".join(_seg)
                               + " · 11년 앞/뒤 +5.3/+8.3%p였지만 해마다 고르기 −3.5%p·다중 검정 p 0.76으로 채택 기준 미달 → 정기 재검증 때 처음 보는 자료로 판정")
                except Exception as _e_c:
                    st.caption(f"후보 그림자 기록 계산 오류: {_e_c}")

            # ── △ 앱 추천 기록 (자동, 12-16): 지금 설정으로 다시 계산한 최근 90일 거래 — 저장 없이 시세에서 매번 다시 만듦
                with st.expander("△ 앱 추천 기록 — 자동 (최근 90일 · 배율 3 · 비용 전)", expanded=False):
                    _tr = []
                    for s_, nm_ in COINS.items():
                        if nm_ not in P_: continue
                        d_ = P_[nm_]; c_ = d_["close"].to_numpy(float); p_ = d_["p"].to_numpy(float); ix = d_.index; sgn = np.sign(p_)
                        k0 = int((ix < _nu - pd.Timedelta(days=90)).sum())          # searchsorted는 시각 단위(ms/ns)가 다르면 오류
                        k = max(k0, 1)
                        while k < len(p_):
                            if sgn[k] != 0 and (sgn[k] != sgn[k - 1] or k == k0):
                                j = k
                                while j + 1 < len(p_) and sgn[j + 1] == sgn[k]: j += 1
                                end = j + 1 if j + 1 < len(p_) else None
                                pnl = float(np.sum(p_[k:(end if end else len(p_) - 1)] * np.diff(c_[k:(end if end else len(p_) - 1) + 1]) / c_[k:(end if end else len(p_) - 1)]) * 1.5)
                                _tr.append({"_t": ix[k], "코인": nm_, "방향": "롱" if sgn[k] > 0 else "숏", "시작 (마감)": (ix[k] + pd.Timedelta(hours=4)).tz_convert("Asia/Seoul").strftime("%m-%d %H시") + (" (이전부터)" if (k == k0 and k0 > 0 and sgn[k0 - 1] == sgn[k]) else ""),
                                            "시작가": round(float(c_[k]), 2), "끝 (마감)": "진행 중" if end is None else (ix[end] + pd.Timedelta(hours=4)).tz_convert("Asia/Seoul").strftime("%m-%d %H시"),
                                            "끝가": round(float(c_[end if end else -1]), 2), "일수": round(((end if end else len(p_) - 1) - k) / 6, 1),
                                            "최대 크기 (자본 대비)": f"{np.max(np.abs(p_[k:j + 1])) * 1.5:.0%}", "손익 (자본 대비)": pnl})
                                k = j + 1
                            else:
                                k += 1
                    if not _tr:
                        st.caption("최근 90일 거래가 없습니다.")
                    else:
                        _tf = pd.DataFrame(_tr).sort_values("_t", ascending=False).drop(columns="_t")
                        _done = _tf[_tf["끝 (마감)"] != "진행 중"]["손익 (자본 대비)"]; _w, _l = _done[_done > 0], _done[_done <= 0]
                        if len(_done) == 0: st.caption("끝난 거래가 아직 없습니다 (진행 중만 있음).")
                        else: st.caption(f"끝난 거래 {len(_done)}번 · 승률 {(_done > 0).mean():.0%} · 평균 이익 {(_w.mean() if len(_w) else 0):+.1%} / 평균 손실 {(_l.mean() if len(_l) else 0):+.1%}"
                                   + (f" (손익비 {_w.mean() / -_l.mean():.1f}배)" if len(_w) and len(_l) and _l.mean() < 0 else "") + f" · 합계 {_done.sum():+.1%} · 11년 평균: 승률 {_HR.get('trades', {}).get('win', 0):.0%} · 손익비 {_HR.get('trades', {}).get('payoff', 0):.1f}배")
                        _tf["손익 (자본 대비)"] = _tf["손익 (자본 대비)"].map(lambda v: f"{v:+.1%}")
                        st.dataframe(_tf, hide_index=True, width="stretch")
                        st.caption("4시간 마감 기준·소수점 수량·비용 전이라 실제 계좌와 조금 다름 · 설정이 바뀌면 과거도 새 설정으로 다시 계산됨 (변경 기록은 근거·검증 탭)")

                # ── △ 내 체결 기록 (자동, 12-16): 내 실전 포지션이 바뀔 때마다 저장 → 그때 앱 방향·마감 뒤 걸린 시간과 비교
                with st.expander("△ 내 체결 기록 — 자동 (포지션을 바꿀 때마다)", expanded=False):
                    _lg = [x_ for x_ in (st.session_state.POS.get("log") or []) if isinstance(x_, dict) and not x_.get("del")]
                    try:
                        _gok = bool(st.secrets.get("GIST_TOKEN")) and bool(st.secrets.get("GIST_ID"))
                    except Exception:
                        _gok = False
                    if not _gok:
                        st.caption("지금은 앱 서버 파일에만 저장돼 앱이 다시 켜지면 지워질 수 있음 — Streamlit Secrets에 GIST_TOKEN·GIST_ID를 넣으면 계속 남음")
                    if not _lg:
                        st.caption("아직 기록이 없습니다 — '카드대로 체결함'을 누르거나 '△ 내 실전 포지션'을 고쳐 '적용'하면 자동으로 쌓입니다.")
                    else:
                        _ft = lambda d_: "없음" if not isinstance(d_, dict) or d_.get("dir") == "없음" or float(d_.get("q", 0) or 0) <= 0 else f"{d_['dir']} {float(d_['q']):g}" + (f" @{float(d_['e']):,.2f}" if float(d_.get('e', 0) or 0) > 0 else "")
                        _rw = []
                        for x_ in reversed(_lg[-60:]):
                            t_ = pd.Timestamp(float(x_.get("t", 0)), unit="s", tz="UTC"); nm_ = COINS.get(x_.get("s"), x_.get("s"))
                            lc = t_.floor("4h"); ad = None
                            if nm_ in P_:
                                d_ = P_[nm_]; k_ = int((d_.index <= lc - pd.Timedelta(hours=4)).sum()) - 1
                                if k_ >= 0: ad = float(np.sign(d_["p"].iloc[k_]))
                            to = x_.get("to") or {}; my = {"롱": 1.0, "숏": -1.0}.get(to.get("dir"), 0.0) if float(to.get("q", 0) or 0) > 0 else 0.0
                            _rw.append({"시각": t_.tz_convert("Asia/Seoul").strftime("%m-%d %H:%M"), "코인": nm_, "바꾸기 전": _ft(x_.get("from")), "바꾼 뒤": _ft(to), "출처": x_.get("src", ""),
                                        "마감 뒤 (분)": int((t_ - lc).total_seconds() // 60), "그때 앱 방향": {1.0: "롱", -1.0: "숏", 0.0: "없음"}.get(ad, "—"),
                                        "방향 일치": "—" if ad is None else ("✓" if my == ad else "✗")})
                        _lf = pd.DataFrame(_rw); _real = _lf[~_lf["출처"].isin(["맞춤", "평단 수정"])]; _m = _real[_real["방향 일치"] != "—"]
                        st.caption(f"기록 {len(_lf)}건 (체결 {len(_real)}건) · 앱 방향과 일치 {(_m['방향 일치'] == '✓').mean():.0%}" if len(_m) else f"기록 {len(_lf)}건 (체결 {len(_real)}건)")
                        if len(_real): st.caption(f"마감 뒤 걸린 시간 중앙 {int(_real['마감 뒤 (분)'].median())}분 (4시간 늦으면 연 −11%p · 시장가는 −18%p — 실전 검증판 미달 때 여기서 원인 확인)")
                        st.dataframe(_lf, hide_index=True, width="stretch")
        except Exception as _e_h:
            st.caption(f"기준 점검판·기록 계산 오류 (수익판은 아래 그대로): {_e_h}")
        st.divider()
        curve, TR = _sim(P_, pd.Timestamp(s_date).tz_localize("Asia/Seoul").tz_convert("UTC"), float(s_cap), float(s_mon), float(mult))
        if curve.empty:
            st.info("시작일이 너무 최근입니다 — 하루 이상 지난 날을 고르세요.")
        else:
            krw = krw_rate()
            dep = float(s_cap) + float(s_mon) * (len(set(curve.index.tz_convert("Asia/Seoul").to_period("M"))) - 1)
            now_e = float(curve.iloc[-1]); prof = now_e - dep
            wk0 = pd.Timestamp.now(tz="Asia/Seoul").normalize() - pd.Timedelta(days=pd.Timestamp.now(tz="Asia/Seoul").dayofweek)
            _cw = curve[curve.index >= wk0.tz_convert("UTC")]
            wk = float(curve.iloc[-1] - (_cw.iloc[0] if len(_cw) else curve.iloc[-1]))
            st.caption(f"{s_date} 부터 앱 카드대로 (배율 {mult}, 지정가, 롱 펀딩 연 10% 가정) 했다면 · 소수점 수량으로 계산 — 실제 최소 단위 때문에 조금 다를 수 있음")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("지금 자산", f"{now_e:,.1f} USDT", f"약 {now_e * krw / 1e4:,.0f}만원", delta_color="off")
            m2.metric("넣은 돈", f"{dep:,.0f} USDT", f"시작 {s_cap:,.0f} + 매달 {s_mon:,.0f}", delta_color="off")
            m3.metric("순이익", f"{prof:+,.1f} USDT", f"{prof / dep:+.1%}")
            m4.metric("이번 주", f"{wk:+,.1f} USDT", f"{wk / max(now_e - wk, 1e-9):+.1%}")
            depl = pd.Series([float(s_cap) + float(s_mon) * (len(set(curve.index[:i + 1].tz_convert("Asia/Seoul").to_period("M"))) - 1) for i in range(len(curve))], index=curve.index)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=curve.index.tz_convert("Asia/Seoul"), y=depl, name="넣은 돈", line=dict(color="#9ca3af", width=1.5, dash="dot")))
            fig.add_trace(go.Scatter(x=curve.index.tz_convert("Asia/Seoul"), y=curve, name="자산", line=dict(color="#2563eb", width=2.4), fill="tonexty", fillcolor="rgba(37,99,235,0.08)"))
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08, x=0), yaxis_title="USDT", plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch", key="gain_curve")
            if not TR.empty:
                done = TR[TR["결과"] != "진행 중"]; wins = done[done["결과"] == "익절"]; loss = done[done["결과"] == "손절"]
                if len(done):
                    st.markdown(f"**끝난 거래 {len(done)}번** · 익절 {len(wins)} · 손절 {len(loss)} · 본전 {(done['결과'] == '본전').sum()} · "
                                f"평균 익절 <span style='color:#15803d'>{wins['손익'].mean() if len(wins) else 0:+.2f}</span> USDT vs 평균 손절 <span style='color:#b91c1c'>{loss['손익'].mean() if len(loss) else 0:+.2f}</span> USDT"
                                + (f" · 가장 큰 익절 {wins['손익'].max():+.2f} ({wins.loc[wins['손익'].idxmax(), '코인']} {wins.loc[wins['손익'].idxmax(), '방향']})" if len(wins) else ""),
                                unsafe_allow_html=True)
                    st.caption("손절이 더 자주 나와도 정상입니다 — 이 방식은 '작게 자주 지고, 가끔 크게 이기는' 구조 (11년 기준 맞는 비율 26~50%).")
                kst = lambda t_: "" if pd.isna(t_) else pd.Timestamp(t_).tz_convert("Asia/Seoul").strftime("%m-%d %H시")
                show = pd.DataFrame({"거래": [f"{c_} {d_} · {kst(a_)}~{kst(b_) or '지금'}" for c_, d_, a_, b_ in zip(TR["코인"], TR["방향"], TR["시작"], TR["끝"])],
                                     "결과": [f"{r_} {g_:+.2f}" + (" · 부분익절" if pt_ else "") for r_, g_, pt_ in zip(TR["결과"], TR["손익"], TR["부분익절"])],
                                     "가격": [f"{a_:,.0f}→{b_:,.0f}" for a_, b_ in zip(TR["진입가"], TR["청산가"])]}).head(15)
                st.dataframe(show, hide_index=True, width="stretch")
            # 다음 목표
            try:
                with open(STATE / ("certainty_flow.json" if (MTF and WAVE and FLOW) else ("certainty_wave.json" if (MTF and WAVE) else ("certainty_mtf.json" if MTF else "certainty.json"))), encoding="utf-8") as _fh:
                    _ct = json.load(_fh)["table"].get(f"{'maker' if MAKER else 'taker'}|{float(mult)}")
                g_med, g_low = (_ct["1년"]["med"], max(_ct["1년"]["p10"], 0.0)) if _ct else (0.4, 0.0)
            except Exception:
                g_med, g_low = 0.4, 0.0
            _e_real = float(equity)                                              # 12-14: 목표 계산은 수익판 가상 잔고가 아니라 △ 설정의 실제 자본으로
            _dep_m = st.number_input("목표 계산용 매달 입금 (만원)", 0.0, 10_000.0, step=5.0, key="plan_dep", help="실제로 매달 넣을 돈. 위 수익판의 매달 추가 입금(가상 기록용)과 따로")
            _dep_u = _dep_m * 1e4 / krw
            MS = SC.milestones(_e_real, krw, _dep_u, g_med, g_low)
            if MS:
                now_m = pd.Timestamp.now(tz="Asia/Seoul")
                fmt_k = lambda x: f"{x / 1e8:g}억" if x >= 1e8 else f"{x / 1e4:,.0f}만"
                fmt_m = lambda m_: "—" if m_ is None else (now_m + pd.DateOffset(months=int(m_))).strftime("%Y-%m") + f" ({m_}개월)"
                st.markdown("**△ 다음 목표까지** (매달 입금 포함, 지금 배율의 과거 1년 성적 기준)")
                st.dataframe(pd.DataFrame({"목표": [fmt_k(r_["목표"]) + "원" for r_ in MS], "보통이면": [fmt_m(r_["중앙"]) for r_ in MS], "나쁜 해가 이어지면": [fmt_m(r_["보수"]) for r_ in MS]}).head(7), hide_index=True, width="stretch")
                st.caption(f"보통 = 연 {g_med:+.0%}, 나쁜 해 = 연 {g_low:+.0%} (그보다 나쁘면 입금만 쌓임). 과거 성적이라 앞으로를 약속하지 않습니다 — 그래도 큰 목표보다 바로 다음 칸을 보는 게 오래 갑니다.")
            try:
                import plan_live as PLv
                st.markdown("**△ 목표 계획 — 배율별 경우의 수** (지금 자산·매달 입금으로 목표 시점까지 3,000번 다시 돌려 본 결과)")
                g1, g2 = st.columns(2)
                _goal = g1.selectbox("목표 금액", ["1억원", "10억원", "50억원"], index=2, key="plan_goal")
                _year = g2.selectbox("목표 시점 (그해 12월)", [2028, 2029, 2030, 2031, 2032, 2033, 2034], index=4, key="plan_year")
                _gk = {"1억원": 1e8, "10억원": 1e9, "50억원": 5e9}[_goal]
                _nowk = pd.Timestamp.now(tz="Asia/Seoul"); _mo = max((int(_year) - _nowk.year) * 12 + 12 - _nowk.month, 1)
                _ml = sorted(set([2.0, 3.0, 4.0] + [float(mult)]))
                _ye = tuple(k_ for k_ in range(_mo) if (_nowk.month + k_ + 1) % 12 == 0); _tx = tuple(k_ for k_ in _ye if _nowk.year + (_nowk.month + k_ + 1) // 12 - 1 >= 2029)
                _pl = st.cache_data(ttl=3600, show_spinner="목표 계획 계산 중…")(PLv.table)
                PT = _pl(str(STATE / "plan_base.json"), round(_e_real, 0), float(_dep_u), int(_mo), tuple(_ml), _gk / krw, year_end=_ye, tax_at=_tx, tax_free=2.5e6 / krw)
                P0 = _pl(str(STATE / "plan_base.json"), round(_e_real, 0), 0.0, int(_mo), tuple(_ml), _gk / krw, year_end=_ye, tax_at=_tx, tax_free=2.5e6 / krw)
                if hasattr(PLv, "table_floor"):                                   # 실제로 쓰는 낙폭 바닥 규칙 (최대 3 = 기본 · 4 = 검증 통과 뒤)
                    _fl = tuple(sorted({3.0, 4.0, 5.0} | ({float(st.session_state.get("mmax", 3.0))} if bmode.startswith("자동") else set())))
                    _pf = st.cache_data(ttl=3600, show_spinner="목표 계획 계산 중…")(PLv.table_floor)
                    PT = _pf(str(STATE / "plan_base.json"), round(_e_real, 0), float(_dep_u), int(_mo), _fl, _gk / krw, year_end=_ye, tax_at=_tx, tax_free=2.5e6 / krw) + PT
                    P0 = _pf(str(STATE / "plan_base.json"), round(_e_real, 0), 0.0, int(_mo), _fl, _gk / krw, year_end=_ye, tax_at=_tx, tax_free=2.5e6 / krw) + P0
                fk = lambda u_: (f"{u_ * krw / 1e8:,.1f}억" if u_ * krw >= 1e8 else f"{u_ * krw / 1e4:,.0f}만")
                _dl = f"월 {_dep_m:g}만원"
                _cur = (f"바닥 {float(st.session_state.get('mmax', 3.0)):g}" if bmode.startswith("자동") else float(mult))
                _bl = lambda b_: ("▶" if b_ == _cur else "") + ({"바닥 3": "바닥3(기본)", "바닥 4": "바닥4(검증 통과 뒤)", "바닥 5": "바닥5(4로 60일 더 뒤)", "바닥 6": "바닥6"}.get(b_, b_) if isinstance(b_, str) else f"고정×{b_:g}")
                st.dataframe(pd.DataFrame({"배율": [_bl(r_["배율"]) for r_ in PT],
                                           "입금0·그대로": [f"달성 {q_['그대로']['p']:.0%} · {fk(q_['그대로']['med'])}" for q_ in P0],
                                           f"{_dep_m:g}만·그대로": [f"달성 {r_['그대로']['p']:.0%} · {fk(r_['그대로']['med'])}" for r_ in PT],
                                           f"{_dep_m:g}만·절반": [f"달성 {r_['절반']['p']:.0%} · {fk(r_['절반']['med'])}" for r_ in PT],
                                           "안 통함": [fk(r_["없음"]["med"]) for r_ in PT],
                                           "도중 낙폭": [f"{r_['그대로']['dd']:.0%} ~ {r_['절반']['dd10']:.0%}" for r_ in PT]}), hide_index=True, width="stretch")
                st.caption(f"실제 자본 {_e_real:,.0f} USDT + {_dl}(≈{_dep_u:,.0f} USDT, 환율 {krw:,.0f}원) · {_mo}달 동안 · 넣을 돈 합계 약 {_dep_m * _mo:,.0f}만원 · 2029년부터 연 이익 중 250만원 넘는 몫 22% 세금 반영 · 금액은 중앙값(절반은 그보다 아래). '바닥' 줄 = 앱이 실제로 쓰는 낙폭 바닥 규칙(달마다 배율 다시 정함), '고정' 줄 = 배율을 안 바꿀 때 · 도중 낙폭은 바닥 줄은 입금 뺀 성과, 고정 줄은 자산 기준이라 서로 비교 못 함. "
                           "12-23부터 코인당 상한(자본 2.5배)·30% 허용 폭·실제 펀딩까지 넣은 실제 카드 손익으로 계산. '과거 그대로' = 비트겟 2022-08~ 검증 성적이 계속됨(가장 낙관적), '절반' = 평균 수익이 절반(검증 성적은 보통 실전에서 깎임), '안 통하면' = 우위 없음. "
                           "낙폭은 월말 기준이라 실제 도중엔 더 깊을 수 있음. 배율을 올리면 목표 확률과 낙폭이 함께 커지고, 안 통하는 세계에서는 더 빨리 잃습니다.")
            except Exception as e_:
                st.caption(f"목표 계획 계산 오류: {e_}")
            st.markdown("""**△ 즐겁게 오래 하는 법**
- **수익은 주·월 단위로 보기** — 4시간마다 보면 절반은 손실이라 지칩니다. 카드는 할 일만 확인하고, 이 탭은 일요일 저녁에 한 번.
- **손절 날은 '규칙을 지킨 날'** — 작게 잃는 게 이 방식의 정상 운영이고, 큰 익절은 그걸 버틴 사람에게만 옵니다.
- **익절이 나오면 일부는 기념으로 현물·저축으로 옮기기** — 수익이 '숫자'가 아니라 '내 것'이 되는 느낌이 오래 하게 만듭니다.
- **배율은 낙폭을 견딜 만큼만** — 잠을 설치는 배율이면 즐거움이 먼저 사라집니다.""")
    except Exception as e:
        st.warning(f"수익판 계산 오류: {e}")

render_journal(tab_trade)
if not errs:
    render_diag(expanded=False, box=tab_info)
