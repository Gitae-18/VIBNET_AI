"""
========================================================================================
 RS-2026-25530252  적응형 TMS 온디바이스 AI 제어기
 PPO 강화학습 Teacher 학습 환경  ―  V0.1 (1단계 PoC)
----------------------------------------------------------------------------------------
 대상 설비 : SCS 100kW Hybrid Cooler  (R410A 증기압축 칠러 + 라디에이터 프리쿨링,
             냉각수 EG50% 루프)  ―  3번째 Schematic 기반
 State/Action/Hard-limit/Reward : SRS_100kW_Hybrid_Cooler v0.1 (4번째 문서)에 1:1 정합
 PPO 하이퍼파라미터 : 협약계획서/1단계보고서 표 2-5 (γ=0.99, GAE λ=0.95, clip=0.2,
             ent_coef=0.01, MLP 12→256→256→4) 동일

 ▣ 설계 의도 (왜 이렇게 짰는가)
   - PPO 는 on-policy 라 "에이전트가 자기 행동으로 다음 상태를 만드는 상호작용형 환경"이
     필요하고, env.step() 이 빨라야(<10ms) 수백만 스텝 학습이 가능함.
   - 그래서 환경을 백엔드 추상화로 분리:
        (A) SurrogateBackend  : 1D gray-box 물리 모델. **지금 바로 학습/테스트 가능**.
                                보고서 2-3절 "계층 2 : RL 상호작용 계층(1D Gray-box)"의
                                구현 프로토타입에 해당.
        (B) MatlabSimscapeBackend : MATLAB Simscape 트윈(아직 미완성)을 matlab.engine 으로
                                호출하는 백엔드. 트윈이 컴파일되면 backend="matlab" 로만 교체.
     → Env / PPO / Reward 코드는 전혀 손대지 않고 백엔드만 갈아끼움.

 ▣ 사용법
     python tms_ppo_v0_1.py --backend surrogate --timesteps 200000   # Teacher 학습
     python tms_ppo_v0_1.py --backend surrogate --eval-only --model ppo_tms_v0_1.zip
     python tms_ppo_v0_1.py --figures                                # 보고서용 그림 생성
     (트윈 완성 후)  python tms_ppo_v0_1.py --backend matlab --timesteps 1000000
========================================================================================
"""
from __future__ import annotations

import argparse
import abc
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------------------
# 0.  SRS 정합 상수 정의  (SRS_100kW_Hybrid_Cooler v0.1)
# ---------------------------------------------------------------------------------------

# --- State Vector 12D  (SRS Section 2) : (name, min, max, sensor 1σ noise) ---------------
STATE_SPEC = [
    ("ambient_temp_c",     -40.0, 125.0, 1.0),   # s0  HC5KDA32  (±3℃ → 보수적 σ=1.0)
    ("ambient_humidity_pct",20.0,  80.0, 1.0),   # s1  HC5KDA32  (±3%RH)
    ("compressor_freq_hz",  40.0,  70.0, 0.2),   # s2  a0 피드백
    ("exv_step",             0.0, 100.0, 0.3),   # s3  a1 피드백
    ("fan_pct",              0.0, 100.0, 0.3),   # s4  a2 피드백
    ("pump_pct",             0.0, 100.0, 0.3),   # s5  a3 피드백
    ("high_pressure_bar",    0.0,  50.0, 0.1),   # s6  DST P110 ±1%FS
    ("high_pressure_temp_c",-40.0, 110.0,0.3),   # s7  ACCPBT NTC
    ("low_pressure_bar",     0.0,  50.0, 0.1),   # s8  DST P110 ±1%FS
    ("low_pressure_temp_c", -40.0, 110.0,0.3),   # s9  ACCPBT NTC
    ("inlet_temp_c",        -25.0,  95.0,0.1),   # s10 NTC  (부하측 복귀수 = T_return)
    ("outlet_temp_c",       -25.0,  95.0,0.1),   # s11 NTC  (부하측 공급수 = T_supply, 제어대상)
]
STATE_NAMES = [s[0] for s in STATE_SPEC]
STATE_LOW   = np.array([s[1] for s in STATE_SPEC], dtype=np.float32)
STATE_HIGH  = np.array([s[2] for s in STATE_SPEC], dtype=np.float32)
STATE_NOISE = np.array([s[3] for s in STATE_SPEC], dtype=np.float32)
N_STATE = len(STATE_SPEC)

# --- Action Vector 4D  (SRS Section 3) : (name, min, max, rate_limit /s) ------------------
#   compressor : 40~70Hz, ramp 제한.  EXV : 0~100 step.  fan/pump : 0~100%.
ACTION_SPEC = [
    ("compressor_freq_hz", 40.0, 70.0,  2.0),    # a0  ramp 2Hz/s (SRS 예시값)
    ("exv_step",            5.0, 100.0, 20.0),   # a1  PPS 기반 (close limit 5 step 가정)
    ("fan_pct",             0.0, 100.0, 25.0),   # a2  EC fan
    ("pump_pct",           20.0, 100.0, 25.0),   # a3  압축기 ON 시 최소 20% 확보
]
ACTION_NAMES = [a[0] for a in ACTION_SPEC]
ACTION_LOW   = np.array([a[1] for a in ACTION_SPEC], dtype=np.float32)
ACTION_HIGH  = np.array([a[2] for a in ACTION_SPEC], dtype=np.float32)
ACTION_RATE  = np.array([a[3] for a in ACTION_SPEC], dtype=np.float32)
N_ACTION = len(ACTION_SPEC)

# --- Hard Limits  (SRS Section 4) ---------------------------------------------------------
@dataclass
class HardLimits:
    T_supply_set: float = 25.0     # ℃  Setpoint (SRS Section 5 Baseline PID)
    T_chip_max:   float = 85.0     # ℃  부하측 최고 온도 → 위반 시 episode 종료 + Fallback
    P_max:        float = 20.0     # bar
    P_min:        float = 3.0      # bar
    comp_min_hz:  float = 40.0     # 안전 운전 하한(26.7Hz 미만 장시간 금지 → 40 운영하한)
    comp_max_hz:  float = 70.0
    comp_warn_hz: float = 70.0     # 초과 시 토출온도 경고
    pump_min_on:  float = 20.0     # 압축기 ON 시 pump 최소 %

# --- Reward 가중치  (SRS Section 7 : R = α·R_temp + β·R_energy + γ·R_safety + δ·R_smooth) --
#   ※ 초기값. 실제값은 5월 SCS 베테랑 운전사 인터뷰(Q1~Q7)로 도출 → 2단계 학습 중 조정.
@dataclass
class RewardWeights:
    alpha: float = 1.5     # R_temp   온도 정밀도 (±3℃ KPI — 1순위)
    beta:  float = 0.30    # R_energy 에너지 효율 (COP 기준, 절대전력 아님)
    gamma: float = 4.0     # R_safety 안전 한계 접근(2차 basin) + 위반(큰 음의 보상)
    delta: float = 0.08    # R_smooth 액추에이터 변동 (마모/rate-limit)


# ---------------------------------------------------------------------------------------
# 1.  백엔드 추상화  ―  Env 는 이 인터페이스만 안다
# ---------------------------------------------------------------------------------------
class TwinBackend(abc.ABC):
    """디지털 트윈(또는 그 surrogate)의 공통 호출 규약.
       env.step() 이 호출하는 유일한 물리 엔진 경계면."""

    @abc.abstractmethod
    def reset(self, rng: np.random.Generator, scenario: dict) -> None:
        """에피소드 초기화. scenario: 외란 시나리오(부하/외기 프로파일 등)."""

    @abc.abstractmethod
    def advance(self, u_phys: np.ndarray, dt: float) -> dict:
        """물리 명령 u_phys(4D, 절대 단위)로 dt[s] 만큼 plant 적분.
           반환 dict 키:
             'state'   : 12D 측정 신호(노이즈 미포함, raw)
             'P_elec'  : 총 소비전력 [kW]   (COP 산출용)
             'Q_load'  : 현재 열부하 [kW]
             'Q_free'  : 라디에이터 프리쿨링 제거열 [kW] (하이브리드 모드 진단)
             'violated': Hard-limit 위반 여부(bool)
             'viol_tag': 위반 항목 문자열
        """


class SurrogateBackend(TwinBackend):
    """1D Gray-box 하이브리드 쿨러 물리 모델 (계층 2 프로토타입).
       - 냉각수 루프(EG50%) lumped thermal capacitance
       - 칠러(R410A 증기압축) : 압축기 주파수 → 증발 냉각열 Q_evap
       - 라디에이터 프리쿨링 : 팬 + 외기 → Q_free  (외기 < 수온일 때만 유효)
       - 펌프 : 수류량 → 부하측 공급/복귀 온도차
       물리식은 '정성적으로 타당한' 그레이박스 수준이며, 실제 트윈으로 교체될 자리 표시(placeholder)."""

    # ---- 물리 파라미터 (대표값; 실측 천이데이터로 System ID 보정될 EP 자리) ----
    C_water   = 180.0     # kJ/℃   냉각수+금속 등가 열용량
    UA_rad    = 2.0       # kW/℃   라디에이터 전열계수(팬 100% 기준)
    cp_water  = 3.6       # kJ/(kg·℃)  EG50% 비열
    rho_flow  = 2.5       # kg/s @ pump100%  최대 질량유량(≈150LPM)
    k_comp    = 1.60      # kW(냉각)/Hz  압축기 주파수→증발열 환산 (70Hz·full≈112kW급)
    comp_kW   = 0.42      # kW(전력)/Hz  압축기 소비전력 (COP≈3.5~4.5급 칠러 정합)
    fan_kW    = 2.5       # kW @ fan100% (cube law)
    pump_kW   = 1.5       # kW @ pump100% (cube law)

    def __init__(self, limits: HardLimits):
        self.lim = limits
        self._t = 0.0
        self._x = None       # 숨은 상태 dict
        self.scn = None
        self.rng = None

    # 부하/외기 외란 프로파일 (SRS Section 8 시나리오 파라미터화) ------------------
    def _load_kW(self, t: float) -> float:
        s = self.scn
        base = s["load_base"]
        # 부하 step (SCN-101) : t_step 시점에 base→peak
        q = base if t < s["load_step_t"] else s["load_peak"]
        # 미세 변동
        q += 3.0 * math.sin(2 * math.pi * t / 90.0)
        return float(np.clip(q, 5.0, 120.0))

    def _ambient_c(self, t: float) -> float:
        s = self.scn
        # 외기 일변동 (SCN-201) : 평균 ± 진폭, 주기 = episode_T 로 압축
        return s["amb_mean"] + s["amb_amp"] * math.sin(2 * math.pi * t / s["amb_period"])

    def reset(self, rng: np.random.Generator, scenario: dict) -> None:
        self.rng = rng
        self.scn = scenario
        self._t = 0.0
        amb = self._ambient_c(0.0)
        # 초기 상태 : setpoint 부근에서 약간 벗어난 곳에서 출발
        self._x = dict(
            T_supply = self.lim.T_supply_set + rng.uniform(-3.0, 6.0),
            T_cond   = amb + 15.0,
            P_high   = 14.0,
            P_low    = 6.0,
            comp = 50.0, exv = 50.0, fan = 50.0, pump = 60.0,
        )

    def advance(self, u_phys: np.ndarray, dt: float) -> dict:
        x = self._x
        self._t += dt
        t = self._t
        comp, exv, fan, pump = [float(v) for v in u_phys]
        x["comp"], x["exv"], x["fan"], x["pump"] = comp, exv, fan, pump

        amb   = self._ambient_c(t)
        humid = float(np.clip(55.0 + 10.0*math.sin(2*math.pi*t/700.0), 20, 80))
        Q_load = self._load_kW(t)

        # --- 수류량 (펌프) ---
        m_dot = self.rho_flow * (pump / 100.0)              # kg/s
        m_dot = max(m_dot, 0.05)

        # --- 응축/증발 압력 (팬·외기·압축기 1차 모델) : 냉각능력보다 먼저 산출 ---
        #   팬↓ 또는 외기↑ → 응축압력 P_high↑ (head pressure)
        x["P_high"] = float(np.clip(8.0 + 0.18*comp + 0.10*max(0, amb-10)
                                    - 0.045*fan + self.rng.normal(0, 0.05), 1.0, 60.0))
        x["P_low"]  = float(np.clip(9.0 - 0.07*comp + 0.05*exv + self.rng.normal(0, 0.04), 0.2, 30.0))
        x["T_cond"] = amb + 8.0 + 0.10*comp - 0.05*fan

        # --- 칠러 증발 냉각열 (압축기 × EXV 과열도 × 증발기 유효도 × 응축압력 패널티) ---
        exv_eff = 0.30 + 0.70 * math.sin(math.pi * np.clip(exv, 0, 100) / 100.0)  # EXV 개도 최적점
        # 증발기 유효도: 수온↓ → LMTD↓ → 냉각능력 자기제한(과냉 폭주 방지, low-P cutout)
        evap_factor = float(np.clip((x["T_supply"] - 2.0) / 20.0, 0.05, 1.30))
        # 응축압력 패널티: head pressure↑(팬↓) → 압축비↑ → 냉각능력↓ (팬을 끄면 손해)
        cap_factor = float(np.clip(1.30 - 0.035 * x["P_high"], 0.25, 1.0))
        Q_evap = self.k_comp * comp * exv_eff * evap_factor * cap_factor  # kW

        # --- 라디에이터 프리쿨링 (팬 + 외기) : 외기가 수온보다 낮을 때만 (하이브리드 핵심) ---
        dT_rad = max(0.0, x["T_supply"] - amb)
        Q_free = self.UA_rad * (0.2 + 0.8 * (fan / 100.0)) * dT_rad   # kW, 단조 증가

        # --- 냉각수 루프 에너지 수지 (Euler 적분) ---
        dT = (Q_load - Q_evap - Q_free) / self.C_water * dt
        x["T_supply"] = float(np.clip(x["T_supply"] + dT, -20.0, 95.0))
        # 부하측 복귀수온 = 공급수온 + 부하/유량 온도상승
        T_rise = Q_load / (m_dot * self.cp_water + 1e-6)
        T_return = float(np.clip(x["T_supply"] + T_rise, -20.0, 95.0))
        # 부하측 칩 온도(가상) : 복귀수온 + 부하 의존 ΔT  (Hard limit T_chip_max 판정용)
        T_chip = T_return + 0.20 * Q_load

        # R410A 포화온도 ≈ 압력의 단조 함수 (선형 근사)
        hp_temp = -10.0 + 1.30 * x["P_high"]
        lp_temp = -28.0 + 1.55 * x["P_low"]

        # --- 소비전력 / COP : 응축압력↑(팬↓) → 압축비↑ → 압축기 전력↑ ---
        head_pen = 1.0 + 0.020 * max(0.0, x["P_high"] - 12.0)
        P_comp = self.comp_kW * comp * head_pen * (1.0 + 0.004*max(0, amb-25))
        P_fan  = self.fan_kW  * (fan/100.0)**3
        P_pump = self.pump_kW * (pump/100.0)**3
        P_elec = P_comp + P_fan + P_pump + 0.3                         # +제어부 기저전력

        # --- Hard-limit 판정 (SRS Section 4) ---
        violated, tag = False, ""
        if T_chip > self.lim.T_chip_max:          violated, tag = True, "T_chip>85"
        elif x["P_high"] > self.lim.P_max:        violated, tag = True, "P_high>20"
        elif x["P_low"] < self.lim.P_min:         violated, tag = True, "P_low<3"
        elif pump < self.lim.pump_min_on:         violated, tag = True, "pump<min(comp ON)"

        raw_state = np.array([
            amb, humid, comp, exv, fan, pump,
            x["P_high"], hp_temp, x["P_low"], lp_temp,
            T_return, x["T_supply"],
        ], dtype=np.float32)

        return dict(state=raw_state, P_elec=float(P_elec), Q_load=float(Q_load),
                    Q_free=float(Q_free), Q_evap=float(Q_evap), T_chip=float(T_chip),
                    violated=violated, viol_tag=tag)


class MatlabSimscapeBackend(TwinBackend):
    """MATLAB Simscape 1D 트윈 호출 백엔드 (트윈 완성 후 활성화).

    MATLAB 측 사전 준비 (AICT/경기대 트윈 산출물):
      function out = tms_twin_step(u, dt)   % u=[comp,exv,fan,pump], 반환 struct
        out.state    = [12x1]   % SRS state vector 순서와 동일
        out.P_elec   = scalar   % kW
        out.Q_load   = scalar;  out.Q_free = scalar;  out.T_chip = scalar
        out.violated = logical;  out.viol_tag = char
      function tms_twin_reset(scenario)     % 외란 시나리오 설정 + 초기화
    Python 측은 그 함수를 matlab.engine 으로 호출만 한다. Env/PPO 코드 변경 없음."""

    def __init__(self, limits: HardLimits, model: str = "tms_twin",
                 fmu_path: Optional[str] = None):
        self.lim = limits
        try:
            import matlab.engine  # noqa
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "MATLAB Engine API for Python 이 필요합니다.\n"
                "  설치: <MATLAB>/extern/engines/python 에서 `python setup.py install`\n"
                "  그리고 tms_twin_step.m / tms_twin_reset.m 를 path 에 두십시오.\n"
                f"  (원본 오류: {e})")
        import matlab.engine
        self.matlab = __import__("matlab")
        self.eng = matlab.engine.start_matlab()
        if fmu_path:                       # FMU 로 컴파일된 경우
            self.eng.load_system(model, nargout=0)
        self.model = model

    def reset(self, rng, scenario):  # pragma: no cover (트윈 필요)
        self.eng.tms_twin_reset(scenario, nargout=0)

    def advance(self, u_phys, dt):   # pragma: no cover (트윈 필요)
        u = self.matlab.double([float(v) for v in u_phys])
        out = self.eng.tms_twin_step(u, float(dt))
        return dict(
            state=np.array(out["state"], dtype=np.float32).flatten(),
            P_elec=float(out["P_elec"]), Q_load=float(out["Q_load"]),
            Q_free=float(out.get("Q_free", 0.0)), Q_evap=float(out.get("Q_evap", 0.0)),
            T_chip=float(out["T_chip"]),
            violated=bool(out["violated"]), viol_tag=str(out.get("viol_tag", "")))


def make_backend(kind: str, limits: HardLimits) -> TwinBackend:
    if kind == "surrogate":
        return SurrogateBackend(limits)
    if kind == "matlab":
        return MatlabSimscapeBackend(limits)
    raise ValueError(f"unknown backend: {kind}")


# ---------------------------------------------------------------------------------------
# 2.  Gymnasium 환경
# ---------------------------------------------------------------------------------------
import gymnasium as gym
from gymnasium import spaces


@dataclass
class EnvConfig:
    dt: float = 2.0                 # [s] RL 의사결정 주기 (master 200ms 보다 coarse, 열계 느림)
    episode_T: float = 600.0        # [s] 1 에피소드 길이 (=300 step)
    domain_randomization: bool = True
    limits: HardLimits = field(default_factory=HardLimits)
    weights: RewardWeights = field(default_factory=RewardWeights)


class HybridCoolerTMSEnv(gym.Env):
    """SCS 100kW Hybrid Cooler 의 PPO 학습 환경.
       관측 = 12D state (정규화), 행동 = 4D 연속(정규화 [-1,1] → 물리단위 + rate-limit)."""
    metadata = {"render_modes": []}

    def __init__(self, backend: str = "surrogate", cfg: Optional[EnvConfig] = None,
                 seed: Optional[int] = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.lim = self.cfg.limits
        self.w = self.cfg.weights
        self.backend = make_backend(backend, self.lim)
        self.n_steps = int(self.cfg.episode_T / self.cfg.dt)

        # 관측 : 12D 를 [low,high] → [-1,1] 정규화
        self.observation_space = spaces.Box(-1.0, 1.0, (N_STATE,), dtype=np.float32)
        # 행동 : 4D [-1,1] (PPO 안정성). step 에서 물리단위로 사상 + rate-limit.
        self.action_space = spaces.Box(-1.0, 1.0, (N_ACTION,), dtype=np.float32)

        self.rng = np.random.default_rng(seed)
        self._u_phys = None      # 현재 액추에이터 절대 상태(rate-limit 누적용)
        self._k = 0
        self._last_info = {}

    # --- 정규화 유틸 ---
    @staticmethod
    def _norm(x, lo, hi):
        return np.clip(2.0 * (x - lo) / (hi - lo) - 1.0, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _denorm(a, lo, hi):
        return (lo + (a + 1.0) * 0.5 * (hi - lo)).astype(np.float32)

    def _sample_scenario(self) -> dict:
        r = self.rng
        if self.cfg.domain_randomization:
            return dict(
                load_base=r.uniform(20, 45), load_peak=r.uniform(60, 100),
                load_step_t=r.uniform(120, 360),
                amb_mean=r.uniform(8, 32), amb_amp=r.uniform(2, 10),
                amb_period=r.uniform(400, 900),
            )
        return dict(load_base=30, load_peak=85, load_step_t=240,
                    amb_mean=20, amb_amp=6, amb_period=600)

    # 재현 가능한 평가/그림용 명명 시나리오 (SRS Section 8 외란 라이브러리 골격)
    _NAMED_SCEN = {
        # 부하 step : 정상부하 30kW → 240s 시점 85kW 급변 (외기 온화·고정)
        "SCN-101": dict(load_base=30, load_peak=85, load_step_t=240,
                        amb_mean=18, amb_amp=2, amb_period=600),
        # 외기 일변동 : 부하 일정·외기 8~32℃ 스윙 (프리쿨링 모드 전환 유도)
        "SCN-201": dict(load_base=55, load_peak=55, load_step_t=9_999,
                        amb_mean=20, amb_amp=12, amb_period=600),
    }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scenario = (options or {}).get("scenario")
        if isinstance(scenario, str):                 # 명명 시나리오 → preset dict
            scenario = dict(self._NAMED_SCEN[scenario])
        if scenario is None:
            scenario = self._sample_scenario()
        self.backend.reset(self.rng, scenario)
        # 액추에이터 초기 절대값(중립)
        self._u_phys = np.array([50.0, 50.0, 50.0, 60.0], dtype=np.float32)
        self._k = 0
        out = self.backend.advance(self._u_phys, self.cfg.dt)
        obs = self._observe(out["state"])
        # PID/policy 가 reset 직후에도 읽을 수 있도록 최소 info 구성
        self._last_info = dict(
            T_supply=float(out["state"][11]), T_set=self.lim.T_supply_set,
            P_elec=out["P_elec"], COP=out["Q_load"]/max(out["P_elec"], 1e-3),
            Q_load=out["Q_load"], Q_free=out["Q_free"], T_chip=out["T_chip"],
            u_phys=self._u_phys.copy(), amb=float(out["state"][0]),
        )
        return obs, {}

    def _observe(self, raw):
        noisy = raw + self.rng.normal(0.0, STATE_NOISE).astype(np.float32)
        return self._norm(noisy, STATE_LOW, STATE_HIGH)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).clip(-1, 1)
        # [-1,1] → 물리 목표값
        target = self._denorm(action, ACTION_LOW, ACTION_HIGH)
        # rate-limit : |Δu| ≤ rate * dt  (SRS Section 3 rate limit / minimum dwell)
        max_step = ACTION_RATE * self.cfg.dt
        delta = np.clip(target - self._u_phys, -max_step, max_step)
        u_prev = self._u_phys.copy()
        self._u_phys = np.clip(self._u_phys + delta, ACTION_LOW, ACTION_HIGH)

        out = self.backend.advance(self._u_phys, self.cfg.dt)
        raw = out["state"]
        T_supply = float(raw[11])

        # ---------------- Reward (SRS Section 7) ----------------
        err = T_supply - self.lim.T_supply_set
        R_temp = -(err ** 2) / 9.0                          # ±3℃ 에서 ≈ -1 스케일
        COP = out["Q_load"] / max(out["P_elec"], 1e-3)
        # 에너지 보상은 '절대 소비전력'이 아니라 'COP(효율)' 기준 — 절대전력 페널티는
        # 팬 정지(소비↓·압력↑) 같은 reward-hack 을 유발하므로 효율 기준으로 설계.
        # COP 가 낮아지는 두 경로(압축기 과구동 / 팬 정지로 인한 head pressure 상승)를
        # 모두 자연스럽게 억제함.
        R_energy = float(np.clip((COP - 3.5) / 3.5, -1.5, 1.0))
        R_smooth = -float(np.mean((self._u_phys - u_prev) / (ACTION_HIGH - ACTION_LOW)) ** 2)
        R_safety = 0.0
        terminated = False
        # (a) soft: 한계까지 충분한 거리(P 6bar / T 15℃)에서부터 '2차(quadratic)' 페널티를
        #     부과해 매끄러운 안전 basin 을 형성 → rate-limit 이 있는 액추에이터가 한계 cliff
        #     도달 전에 미리 회피하도록 유도(Safety Bound 설계 정합).
        P_high, P_low, T_chip = float(raw[6]), float(raw[8]), float(out["T_chip"])
        soft = 0.0
        if P_high > self.lim.P_max - 6.0:                            # 14bar 부터
            soft += ((P_high - (self.lim.P_max - 6.0)) / 6.0) ** 2
        if P_low < self.lim.P_min + 2.0:                            # 5bar 부터
            soft += ((self.lim.P_min + 2.0 - P_low) / 2.0) ** 2
        if T_chip > self.lim.T_chip_max - 15.0:                     # 70℃ 부터
            soft += ((T_chip - (self.lim.T_chip_max - 15.0)) / 15.0) ** 2
        R_safety -= soft
        # (b) hard: 한계 위반 시 episode 를 종료하지 않음(중요).
        #     - 종료형 설계는 "빨리 죽어 누적 페널티를 회피"하는 suicidal-agent 를 유발함.
        #     - 실제 시스템도 한계 위반 시 즉시 정지가 아니라 PID Fallback 이 개입해 복귀시킴
        #       (M5 dual-MCU lockstep). 따라서 위반 상태가 '지속되는 동안' 매 스텝 큰 페널티를
        #       부과하고, 정책이 다음 스텝에 액추에이터를 되돌려 스스로 복귀하도록 유도함.
        if out["violated"]:
            R_safety -= 3.0
        terminated = False                      # time-limit truncation 으로만 종료
        # ±3℃ 진입 보너스(작게)
        in_band = 0.2 if abs(err) <= 3.0 else 0.0

        reward = (self.w.alpha * R_temp + self.w.beta * R_energy
                  + self.w.gamma * R_safety + self.w.delta * R_smooth + in_band)

        self._k += 1
        truncated = self._k >= self.n_steps
        info = dict(
            T_supply=T_supply, T_set=self.lim.T_supply_set, err=err,
            P_elec=out["P_elec"], COP=COP, Q_load=out["Q_load"],
            Q_free=out["Q_free"], T_chip=out["T_chip"],
            r_temp=self.w.alpha*R_temp, r_energy=self.w.beta*R_energy,
            r_safety=self.w.gamma*R_safety, r_smooth=self.w.delta*R_smooth,
            u_phys=self._u_phys.copy(), violated=out["violated"], viol_tag=out["viol_tag"],
            P_high=P_high, P_low=P_low, amb=float(raw[0]),
        )
        self._last_info = info
        obs = self._observe(raw)
        return obs, float(reward), terminated, truncated, info


# ---------------------------------------------------------------------------------------
# 3.  Baseline PID  (SRS Section 5 : setpoint 25℃, Kp=5, Ki=30, Kd=0)
#     RL Teacher 의 성능 비교 reference. 공급수온 오차로 압축기 주파수를 조절(단일 루프).
# ---------------------------------------------------------------------------------------
class BaselinePID:
    def __init__(self, lim: HardLimits, dt: float, Kp=5.0, Ki=30.0, Kd=0.0):
        self.lim, self.dt = lim, dt
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.reset()

    def reset(self):
        self._i = 0.0
        self._prev = 0.0

    def act(self, info: dict) -> np.ndarray:
        # 오차 = 공급수온 - setpoint  (양수면 너무 뜨거움 → 냉방↑)
        e = info["T_supply"] - self.lim.T_supply_set
        self._i = np.clip(self._i + e * self.dt, -50, 50)
        d = (e - self._prev) / self.dt
        self._prev = e
        u_comp = 50.0 + (self.Kp * e + self.Ki/10.0 * self._i + self.Kd * d)
        comp = float(np.clip(u_comp, self.lim.comp_min_hz, self.lim.comp_max_hz))
        # 보조 액추에이터는 고정 룰(현 SCS 제품 방식): 팬/펌프/EXV 일정
        exv, fan, pump = 55.0, 60.0, 70.0
        phys = np.array([comp, exv, fan, pump], dtype=np.float32)
        # Env 가 [-1,1] 을 기대 → 역정규화
        return np.clip(2*(phys-ACTION_LOW)/(ACTION_HIGH-ACTION_LOW)-1, -1, 1).astype(np.float32)


# ---------------------------------------------------------------------------------------
# 4.  학습 / 평가
# ---------------------------------------------------------------------------------------
def make_ppo(env, seed=0):
    """SB3 PPO. 하이퍼파라미터 = 1단계보고서 표 2-5 (γ=0.99, GAE λ=0.95, clip=0.2,
       ent_coef=0.01, net 12→256→256→4)."""
    from stable_baselines3 import PPO
    return PPO(
        "MlpPolicy", env, seed=seed, verbose=0,
        learning_rate=3e-4, n_steps=2048, batch_size=256, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),   # Teacher MLP 12→256→256→4
    )


def rollout(env, policy_fn, scenario=None, seed=0):
    """1 에피소드 실행, 시계열 로그 반환."""
    obs, _ = env.reset(seed=seed, options={"scenario": scenario} if scenario else None)
    log = {k: [] for k in ("t", "T_supply", "T_set", "P_elec", "COP", "Q_load",
                            "Q_free", "amb", "comp", "exv", "fan", "pump", "P_high",
                            "r_temp", "r_energy", "r_safety", "r_smooth")}
    done = False
    k = 0
    while not done:
        a = policy_fn(obs, env._last_info)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        log["t"].append(k * env.cfg.dt)
        log["T_supply"].append(info["T_supply"]); log["T_set"].append(info["T_set"])
        log["P_elec"].append(info["P_elec"]);     log["COP"].append(info["COP"])
        log["Q_load"].append(info["Q_load"]);     log["Q_free"].append(info["Q_free"])
        log["amb"].append(info["amb"]); log["P_high"].append(info["P_high"])
        u = info["u_phys"]
        log["comp"].append(u[0]); log["exv"].append(u[1]); log["fan"].append(u[2]); log["pump"].append(u[3])
        for rk in ("r_temp", "r_energy", "r_safety", "r_smooth"):
            log[rk].append(info[rk])
        k += 1
    return {k: np.array(v) for k, v in log.items()}


def train(backend="surrogate", timesteps=200_000, seed=0, save="ppo_tms_v0_1.zip",
          log_curve_path=None):
    from stable_baselines3.common.callbacks import BaseCallback

    env = HybridCoolerTMSEnv(backend=backend, seed=seed)

    class CurveCB(BaseCallback):
        """에피소드 보상 학습곡선 기록."""
        def __init__(self):
            super().__init__()
            self.t, self.ep_rew = [], []
        def _on_step(self):
            for info in self.locals.get("infos", []):
                ep = info.get("episode")
                if ep is not None:
                    self.t.append(self.num_timesteps)
                    self.ep_rew.append(ep["r"])
            return True

    cb = CurveCB()
    model = make_ppo(env, seed=seed)
    print(f"[train] backend={backend} timesteps={timesteps} ...")
    model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
    model.save(save)
    print(f"[train] saved → {save}  (episodes logged: {len(cb.ep_rew)})")
    if log_curve_path is not None:
        np.savez(log_curve_path, t=np.array(cb.t), rew=np.array(cb.ep_rew))
    return model, np.array(cb.t), np.array(cb.ep_rew)


# ---------------------------------------------------------------------------------------
# 5.  보고서용 그림 생성
# ---------------------------------------------------------------------------------------
def _set_korean_font():
    import matplotlib
    import matplotlib.font_manager as fm
    for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
        if os.path.exists(cand):
            fm.fontManager.addfont(cand)
            matplotlib.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def generate_report_figures(outdir=".", timesteps=60_000, seed=1,
                            model=None, curve=None):
    """보고서 3-1절 '계획 외 성과' 증빙용 그림 5종 생성.
       model/curve 가 주어지면 학습을 건너뛰고 렌더링만 수행(학습/렌더 분리)."""
    import matplotlib.pyplot as plt
    _set_korean_font()
    os.makedirs(outdir, exist_ok=True)
    C = dict(rl="#1f4e9c", pid="#b22222", set="#222", free="#2e8b57", grid="#dddddd",
             band="#9ecae1", comp="#1f4e9c", exv="#d97706", fan="#2e8b57", pump="#7b3fa0")

    # ---- 학습 (또는 사전학습 모델 재사용) ----
    if model is None:
        model, t_curve, rew_curve = train(timesteps=timesteps, seed=seed,
                                          save=os.path.join(outdir, "ppo_tms_v0_1.zip"))
    else:
        t_curve, rew_curve = curve if curve is not None else (np.array([]), np.array([]))
    env = HybridCoolerTMSEnv(backend="surrogate", seed=123)

    # 고정 평가 시나리오(부하 step + 외기 변동) — RL vs PID 동일 조건
    eval_scn = dict(load_base=30, load_peak=88, load_step_t=240,
                    amb_mean=18, amb_amp=8, amb_period=600)
    env.cfg.domain_randomization = False

    def rl_policy(obs, info):
        a, _ = model.predict(obs, deterministic=True)
        return a
    pid = BaselinePID(env.lim, env.cfg.dt)
    def pid_policy(obs, info):
        return pid.act(info)

    rl = rollout(env, rl_policy, scenario=eval_scn, seed=7)
    pid.reset()
    pidlog = rollout(env, pid_policy, scenario=eval_scn, seed=7)

    figs = []

    # ===== FIG 1 : PPO 학습곡선 =====
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    if len(rew_curve) > 1:
        ax.plot(t_curve, rew_curve, color=C["grid"], lw=1, label="에피소드 보상")
        w = max(5, len(rew_curve)//20)
        mov = np.convolve(rew_curve, np.ones(w)/w, mode="valid")
        ax.plot(t_curve[w-1:], mov, color=C["rl"], lw=2.2, label=f"이동평균(window={w})")
    ax.set_xlabel("학습 스텝 (timesteps)"); ax.set_ylabel("에피소드 누적 보상")
    ax.set_title("PPO Teacher 학습곡선 — 보상 수렴 (V0.1, surrogate twin)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    ax.text(0.012, 0.97, "RS-2026-25530252 · 1단계 PoC", transform=ax.transAxes,
            fontsize=7.5, va="top", color="#888")
    p = os.path.join(outdir, "fig1_ppo_learning_curve.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); figs.append(p)

    # ===== FIG 2 : 공급수온 추종 (RL vs PID) =====
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=130)
    ts = pidlog["t"]
    ax.axhspan(env.lim.T_supply_set-3, env.lim.T_supply_set+3, color=C["band"], alpha=0.30,
               label="목표 정밀도 ±3℃")
    ax.axhline(env.lim.T_supply_set, color=C["set"], ls="--", lw=1.2, label="Setpoint 25℃")
    ax.plot(pidlog["t"], pidlog["T_supply"], color=C["pid"], lw=1.6, label="Baseline PID")
    ax.plot(rl["t"], rl["T_supply"], color=C["rl"], lw=1.8, label="PPO RL (V0.1)")
    # 부하 step 표시
    ax.axvline(eval_scn["load_step_t"], color="#888", ls=":", lw=1)
    ax.annotate("부하 step\n30→88kW", (eval_scn["load_step_t"], ax.get_ylim()[1]),
                fontsize=8, color="#555", ha="left", va="top")
    ax.set_xlabel("시간 [s]"); ax.set_ylabel("공급수온 T_supply [℃]")
    ax.set_title("외란 하 공급수온 추종 — PPO RL vs Baseline PID", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5); ax.grid(alpha=0.3)
    # RMSE 박스
    rl_rmse = np.sqrt(np.mean((rl["T_supply"]-rl["T_set"])**2))
    pid_rmse = np.sqrt(np.mean((pidlog["T_supply"]-pidlog["T_set"])**2))
    ax.text(0.012, 0.03, f"정상상태 RMSE  ·  RL {rl_rmse:.2f}℃  vs  PID {pid_rmse:.2f}℃",
            transform=ax.transAxes, fontsize=9, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
    p = os.path.join(outdir, "fig2_temp_tracking.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); figs.append(p)

    # ===== FIG 3 : 4채널 액추에이터 협조 제어 (RL) =====
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.0), dpi=130, sharex=True)
    chans = [("comp","압축기 주파수 [Hz]",C["comp"]),("exv","EXV 개도 [step]",C["exv"]),
             ("fan","팬 [%]",C["fan"]),("pump","펌프 [%]",C["pump"])]
    for axi, (k, lab, col) in zip(axs.flat, chans):
        axi.plot(rl["t"], rl[k], color=col, lw=1.7)
        axi.set_title(lab, fontsize=10); axi.grid(alpha=0.3)
    for axi in axs[1]:
        axi.set_xlabel("시간 [s]")
    fig.suptitle("PPO RL 4채널 액추에이터 협조 제어 (rate-limit 준수) — V0.1",
                 fontsize=12, fontweight="bold")
    p = os.path.join(outdir, "fig3_action_profiles.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); figs.append(p)

    # ===== FIG 4 : 하이브리드 프리쿨링 활용 + COP =====
    fig, ax1 = plt.subplots(figsize=(7.8, 4.2), dpi=130)
    ax1.plot(rl["t"], rl["amb"], color="#888", lw=1.4, label="외기온도 [℃]")
    ax1.fill_between(rl["t"], 0, rl["Q_free"], color=C["free"], alpha=0.35,
                     label="라디에이터 프리쿨링 Q_free [kW]")
    ax1.set_xlabel("시간 [s]"); ax1.set_ylabel("외기온도 / 프리쿨링 [℃, kW]")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(rl["t"], rl["COP"], color=C["rl"], lw=1.8, label="COP (RL)")
    ax2.plot(pidlog["t"], pidlog["COP"], color=C["pid"], lw=1.4, ls="--", label="COP (PID)")
    ax2.set_ylabel("COP")
    l1,la1 = ax1.get_legend_handles_labels(); l2,la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1+l2, la1+la2, loc="upper right", fontsize=8.2, ncol=2)
    rl_cop = np.mean(rl["COP"][len(rl["COP"])//3:]); pid_cop = np.mean(pidlog["COP"][len(pidlog["COP"])//3:])
    gain = (rl_cop/pid_cop - 1)*100
    ax1.set_title(f"하이브리드 프리쿨링 활용 & COP — RL 평균 COP {rl_cop:.2f} (PID 대비 {gain:+.1f}%)",
                  fontsize=11.5, fontweight="bold")
    p = os.path.join(outdir, "fig4_hybrid_cop.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); figs.append(p)

    # ===== FIG 5 : 보상 구성요소 분해 =====
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=130)
    for k, lab, col in [("r_temp","R_temp (온도정밀도)",C["rl"]),
                        ("r_energy","R_energy (에너지)",C["free"]),
                        ("r_smooth","R_smooth (액추에이터 변동)",C["exv"]),
                        ("r_safety","R_safety (안전)",C["pid"])]:
        ax.plot(rl["t"], np.cumsum(rl[k]), color=col, lw=1.7, label=lab)
    ax.set_xlabel("시간 [s]"); ax.set_ylabel("누적 보상 기여")
    ax.set_title("Reward 구성요소 누적 기여 — α·R_temp+β·R_energy+γ·R_safety+δ·R_smooth",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5); ax.grid(alpha=0.3)
    p = os.path.join(outdir, "fig5_reward_decomposition.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); figs.append(p)

    # 요약 지표 저장
    summary = dict(rl_rmse=float(rl_rmse), pid_rmse=float(pid_rmse),
                   rl_cop=float(rl_cop), pid_cop=float(pid_cop), cop_gain_pct=float(gain),
                   episodes=int(len(rew_curve)))
    print("[figures] summary:", summary)
    return figs, summary


# ---------------------------------------------------------------------------------------
# 6.  CLI
# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="TMS PPO V0.1 (RS-2026-25530252)")
    ap.add_argument("--backend", choices=["surrogate", "matlab"], default="surrogate")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="ppo_tms_v0_1.zip")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--figures", action="store_true", help="보고서용 그림 5종 생성")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    if args.figures:
        generate_report_figures(outdir=args.outdir, timesteps=min(args.timesteps, 80_000))
        return
    if args.eval_only:
        from stable_baselines3 import PPO
        env = HybridCoolerTMSEnv(backend=args.backend, seed=args.seed)
        model = PPO.load(args.model)
        log = rollout(env, lambda o, i: model.predict(o, deterministic=True)[0])
        rmse = np.sqrt(np.mean((log["T_supply"]-log["T_set"])**2))
        print(f"[eval] T_supply RMSE = {rmse:.3f} ℃ | 평균 COP = {np.mean(log['COP']):.2f}")
        return
    train(backend=args.backend, timesteps=args.timesteps, seed=args.seed, save=args.model)


if __name__ == "__main__":
    main()
