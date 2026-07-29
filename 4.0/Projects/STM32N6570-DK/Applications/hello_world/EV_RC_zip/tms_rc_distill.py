# -*- coding: utf-8 -*-
"""
RS-2026-25530252 — PPO Teacher → Reservoir Computing(RC) 정책 증류 + 온디바이스 추론 PoC
========================================================================================
강화학습 및 레저버 컴퓨팅 융합 기반 적응형 TMS 온디바이스 AI 제어기 / 공동기관 AICT
대외비(Confidential) — 본 코드/데이터는 과제 내부 검토 목적에 한함.

[ 목적 ]
  1단계에서 작성한 PPO V0.1(tms_ppo_v0_1.py)이 산출한 Teacher 정책을, STM32N6/EV 보드에
  탑재 가능한 초경량 RC(Echo State Network) Student 모델로 '정책 증류'하는 시범 워크플로우.
  아직 Teacher가 충분히 수렴한 상태가 아니어도, 전체 파이프라인(증류→양자화→추론 PoC)을
  end-to-end로 가동해 EV 보드 추론 지연/메모리 footprint를 개념 증명(PoC)하는 데 초점.

[ 보고서 정합 ]
  - 표 2-6 RC Student 사양 : 200 노드 / 10% sparse / Spectral radius 0.9 / Leak 0.3 /
                             W_out 200×4(+bias) / INT8 / <100KB
  - 표 2-7 메모리 맵        : AI 모델 영역(RC) 100KB 예산
  - 표 2-8 추론 지연        : 약 7,200 MAC → 0.3~0.7ms(목표 1ms, 마진 ≥30%)
  - 표 2-9 현장 적응        : W_out만 Ridge 폐형해로 재보정(증류와 동일 메커니즘)

[ 워크플로우 ]
  (1) Teacher rollout 수집     : (상태 12D, Teacher 행동 4D) 쌍 수집  -> U, Y
  (2) 고정 Reservoir 구성      : W_in, W_res(sparse, SR=0.9), bias  (학습 대상 아님)
  (3) Ridge 폐형해로 W_out 증류 : W_out = (XᵀX + λI)⁻¹XᵀY,  λ는 GCV 자동선택
  (4) INT8 양자화              : 대칭 per-matrix int8 (배포 footprint/수치 검증)
  (5) 온디바이스 추론 PoC      : MAC 카운트 / 메모리 footprint / 호스트 지연 / NPU 지연 추정
  (6) 폐루프 검증              : RC Student를 제어기로 투입해 Teacher 대비 추종/안전 비교

[ 사용 ]
  python tms_rc_distill.py --teacher ppo_long.zip --episodes 24 --outdir rc_out --quantize
  (teacher .zip 미지정/부재 시, 데모용 소형 Teacher를 즉석 학습 — PoC 배선 검증 목적)

주의: 호스트(numpy) 지연은 '상대 sanity check'일 뿐이며, EV 보드 절대 지연은
      MAC수 ÷ NPU throughput + 오버헤드로 '추정'한다. 실측은 2단계 M3에서
      STM32N6 GPIO 토글 → 오실로스코프로 확정(보고서 표 2-8 각주와 동일 입장).
"""

from __future__ import annotations
import os, sys, time, argparse, json
from dataclasses import dataclass, asdict, field
from typing import Callable, List, Tuple, Dict, Optional

import numpy as np
from scipy import sparse

# 동일 디렉터리의 PPO V0.1 모듈 재사용 (환경/Teacher/rollout)
import tms_ppo_v0_1 as tms

N_STATE = len(tms.STATE_SPEC)     # 12
N_ACTION = len(tms.ACTION_SPEC)   # 4


# ============================================================================
# 1) RC(Echo State Network) 구성  — 표 2-6 사양
# ============================================================================
@dataclass
class RCConfig:
    n_in: int = N_STATE            # 12 (정규화된 상태)
    n_out: int = N_ACTION          # 4  (정규화된 행동)
    n_reservoir: int = 200         # 노드 수            (표 2-6)
    density: float = 0.10          # 연결 희소성 10%    (표 2-6)
    spectral_radius: float = 0.90  # Echo State Property (표 2-6)
    leak_rate: float = 0.30        # 누설적분 계수      (표 2-6)
    input_scaling: float = 1.0     # W_in 스케일
    bias_scaling: float = 0.10     # 바이어스 스케일
    washout: int = 30              # 에피소드별 초기 과도구간 폐기(증류 학습용)
    ridge_lambdas: Tuple[float, ...] = (
        1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)  # GCV 후보
    seed: int = 20260601


def build_reservoir(cfg: RCConfig):
    """고정 Reservoir(W_in, W_res, b) 생성. 학습 대상이 아님(시드 고정 재현)."""
    rng = np.random.default_rng(cfg.seed)
    # 입력 가중치: dense, [-1,1] uniform
    W_in = rng.uniform(-1.0, 1.0, size=(cfg.n_reservoir, cfg.n_in)).astype(np.float32)
    W_in *= cfg.input_scaling
    # 바이어스
    b = rng.uniform(-1.0, 1.0, size=cfg.n_reservoir).astype(np.float32) * cfg.bias_scaling
    # 순환 가중치: sparse(밀도 density), 스펙트럴 반경 = spectral_radius 로 재정규화
    nnz = int(round(cfg.density * cfg.n_reservoir * cfg.n_reservoir))
    rows = rng.integers(0, cfg.n_reservoir, size=nnz)
    cols = rng.integers(0, cfg.n_reservoir, size=nnz)
    vals = rng.uniform(-1.0, 1.0, size=nnz).astype(np.float32)
    W = sparse.csr_matrix((vals, (rows, cols)),
                          shape=(cfg.n_reservoir, cfg.n_reservoir), dtype=np.float32)
    W.sum_duplicates()
    # 최대 고유값 크기(스펙트럴 반경) 추정 후 재스케일
    try:
        eigs = sparse.linalg.eigs(W, k=1, which="LM", return_eigenvectors=False,
                                  maxiter=2000, tol=1e-4)
        sr = float(np.abs(eigs[0]))
    except Exception:
        # fallback: dense power iteration
        sr = float(np.max(np.abs(np.linalg.eigvals(W.toarray()))))
    if sr > 0:
        W = W * (cfg.spectral_radius / sr)
    return W_in, W.tocsr().astype(np.float32), b


def reservoir_run(W_in, W_res, b, U: np.ndarray, leak: float,
                  x0: Optional[np.ndarray] = None) -> np.ndarray:
    """상태 시퀀스 U(T×n_in) → reservoir 상태 X(T×n_reservoir).  누설적분형 ESN 갱신."""
    T = U.shape[0]
    n = W_in.shape[0]
    x = np.zeros(n, dtype=np.float32) if x0 is None else x0.astype(np.float32).copy()
    X = np.empty((T, n), dtype=np.float32)
    Wr = W_res  # csr
    for t in range(T):
        pre = W_in @ U[t] + Wr @ x + b
        x = (1.0 - leak) * x + leak * np.tanh(pre)
        X[t] = x
    return X


# ============================================================================
# 2) RC 정책(Student)  — reservoir + 선형 readout W_out
# ============================================================================
class RCPolicy:
    """고정 Reservoir + 선형 readout. W_out 만이 학습/현장적응 대상(표 2-9)."""

    def __init__(self, cfg: RCConfig):
        self.cfg = cfg
        self.W_in, self.W_res, self.b = build_reservoir(cfg)
        self.W_out: Optional[np.ndarray] = None   # (n_out, n_reservoir+1) — bias 포함
        self.best_lambda: Optional[float] = None
        self._x = np.zeros(cfg.n_reservoir, dtype=np.float32)  # 추론용 내부 상태

    # ---- 증류(=Ridge 폐형해, GCV λ 자동선택) -------------------------------
    def fit_readout(self, X: np.ndarray, Y: np.ndarray) -> Dict:
        """X(N×n_res) 상태특징, Y(N×n_out) Teacher 행동 → W_out 폐형해.
           λ는 GCV로 자동선택(표 2-9 LOOCV/GCV 정합). bias 열 추가."""
        N = X.shape[0]
        Xb = np.concatenate([X, np.ones((N, 1), dtype=np.float32)], axis=1)  # bias 열
        # 한 번의 SVD로 모든 λ에 대한 GCV를 닫힌형으로 계산
        U, s, Vt = np.linalg.svd(Xb, full_matrices=False)   # Xb = U diag(s) Vt
        UtY = U.T @ Y                                        # (r×n_out)
        s2 = s ** 2
        Y_norm2 = np.sum(Y ** 2, axis=0)                    # 출력별 ||Y||²
        proj_norm2 = np.sum(UtY ** 2, axis=0)              # Σ_j ||u_jᵀY||²
        null2 = np.maximum(Y_norm2 - proj_norm2, 0.0)       # null-space 잔차(출력별)

        best = (np.inf, None, None)
        gcv_curve = []
        for lam in self.cfg.ridge_lambdas:
            filt = lam / (s2 + lam)                          # (r,)
            resid = np.sum((filt[:, None] ** 2) * (UtY ** 2), axis=0) + null2  # 출력별 잔차
            trH = float(np.sum(s2 / (s2 + lam)))            # 유효자유도
            denom = (1.0 - trH / N) ** 2 + 1e-12
            gcv = float(np.mean(resid) / N / denom)         # 출력 평균 GCV
            gcv_curve.append((lam, gcv))
            if gcv < best[0]:
                best = (gcv, lam, filt)
        _, lam, filt = best
        # 최적 λ로 W_out 복원:  W = V diag(s/(s²+λ)) Uᵀ Y
        coef = (s / (s2 + lam))[:, None] * UtY              # (r×n_out)
        W = (Vt.T @ coef).T                                 # (n_out × (n_res+1))
        self.W_out = W.astype(np.float32)
        self.best_lambda = lam
        Yhat = Xb @ self.W_out.T
        rmse = float(np.sqrt(np.mean((Yhat - Y) ** 2)))
        return dict(best_lambda=lam, train_action_rmse=rmse,
                    gcv_curve=gcv_curve, n_samples=N, eff_dof=float(np.sum(s2/(s2+lam))))

    # ---- 단일 스텝 추론(float, 폐루프 제어용) -----------------------------
    def reset_state(self):
        self._x = np.zeros(self.cfg.n_reservoir, dtype=np.float32)

    def step_float(self, u: np.ndarray) -> np.ndarray:
        pre = self.W_in @ u + self.W_res @ self._x + self.b
        self._x = (1.0 - self.cfg.leak_rate) * self._x + self.cfg.leak_rate * np.tanh(pre)
        feat = np.concatenate([self._x, [1.0]]).astype(np.float32)
        return (self.W_out @ feat).astype(np.float32)

    def act(self, obs: np.ndarray, info=None) -> np.ndarray:
        """rollout 호환 policy_fn. 정규화 행동을 [-1,1]로 클리핑하여 반환."""
        a = self.step_float(np.asarray(obs, dtype=np.float32))
        return np.clip(a, -1.0, 1.0)

    # ---- 메타 ----
    def n_res_nnz(self) -> int:
        return int(self.W_res.nnz)


# ============================================================================
# 3) Teacher 데이터 수집 & 증류 드라이버
# ============================================================================
def _rollout_collect(env, policy_fn, scenario=None, seed=0) -> Dict:
    """env를 직접 스텝하며 (obs, action) 및 텔레메트리를 기록(rollout이 obs/act를
       남기지 않으므로 RC 모듈 자체 수집 루프). policy_fn(obs, info)->정규화 행동."""
    opts = {"scenario": scenario} if scenario else None
    obs, info = env.reset(seed=seed, options=opts)
    O, A, Tsup, Tset, COP, Phigh = [], [], [], [], [], []
    done = False
    while not done:
        a = np.asarray(policy_fn(obs, info), dtype=np.float32)
        O.append(np.asarray(obs, dtype=np.float32)); A.append(a)
        obs, _r, term, trunc, info = env.step(a)
        Tsup.append(info["T_supply"]); Tset.append(info["T_set"])
        COP.append(info["COP"]); Phigh.append(info["P_high"])
        done = bool(term or trunc)
    return dict(obs=np.array(O, np.float32), act=np.array(A, np.float32),
                t=np.arange(len(O)) * env.cfg.dt,
                T_supply=np.array(Tsup), T_set=np.array(Tset),
                COP=np.array(COP), P_high=np.array(Phigh))


def collect_teacher_data(env, teacher_predict: Callable[[np.ndarray], np.ndarray],
                         episodes: int, seed: int = 0
                         ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Teacher 정책을 다양한 시나리오/시드로 rollout → 에피소드별 (U, Y) 리스트."""
    named = list(tms.HybridCoolerTMSEnv._NAMED_SCEN.keys())  # ['SCN-101','SCN-201']
    data = []
    for ep in range(episodes):
        # 절반은 명명 시나리오(재현), 절반은 무작위(다양성)
        scn = named[ep % len(named)] if ep % 2 == 0 else None
        log = _rollout_collect(env, lambda o, i=None: teacher_predict(o),
                               scenario=scn, seed=seed + ep)
        data.append((log["obs"], log["act"]))
    return data


def distill(rc: RCPolicy, ep_data: List[Tuple[np.ndarray, np.ndarray]]) -> Dict:
    """에피소드별로 reservoir를 돌려 상태특징 X를 만들고(에피소드마다 washout 폐기),
       전체를 모아 Ridge 폐형해로 W_out을 학습(=정책 증류)."""
    Xs, Ys = [], []
    wo = rc.cfg.washout
    for (U, Y) in ep_data:
        X = reservoir_run(rc.W_in, rc.W_res, rc.b, U, rc.cfg.leak_rate)  # 상태 reset/에피소드
        if X.shape[0] > wo:
            Xs.append(X[wo:]); Ys.append(Y[wo:])
    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    info = rc.fit_readout(X, Y)
    info["total_steps"] = int(sum(u.shape[0] for u, _ in ep_data))
    info["episodes"] = len(ep_data)
    return info


# ============================================================================
# 4) INT8 양자화 (배포 footprint / 수치 검증)
# ============================================================================
def quantize_sym_int8(M: np.ndarray) -> Tuple[np.ndarray, float]:
    """대칭 per-matrix int8 양자화. 반환: (int8 배열, scale).  값 ≈ int8 * scale."""
    amax = float(np.max(np.abs(M))) if M.size else 1.0
    scale = (amax / 127.0) if amax > 0 else 1.0
    q = np.clip(np.round(M / scale), -127, 127).astype(np.int8)
    return q, scale


@dataclass
class QuantRC:
    """INT8 양자화 RC 모델(배포 표현). 정수 추론 경로를 포함."""
    cfg: RCConfig
    W_in_q: np.ndarray; W_in_s: float
    Wres_data_q: np.ndarray; Wres_indices: np.ndarray; Wres_indptr: np.ndarray; Wres_s: float
    b: np.ndarray
    W_out_q: np.ndarray; W_out_s: float
    _x: np.ndarray = field(default=None)

    def reset_state(self):
        self._x = np.zeros(self.cfg.n_reservoir, dtype=np.float32)

    def step(self, u: np.ndarray) -> np.ndarray:
        """배포 추론 경로: int8 가중치 × 입력, int32 누산 → dequant.  (MCU 수치 모사)
           활성화/상태는 float tanh(LUT 대체)로 유지 — MCU에서는 고정소수 LUT로 구현."""
        n = self.cfg.n_reservoir
        # 입력 투영 (W_in_q int8) — int8 가중치 × float 입력
        proj_in = (self.W_in_q.astype(np.float32) @ u) * self.W_in_s
        # 순환 (sparse int8) — CSR int32 누산
        Wres = sparse.csr_matrix((self.Wres_data_q.astype(np.float32),
                                  self.Wres_indices, self.Wres_indptr), shape=(n, n))
        proj_res = (Wres @ self._x) * self.Wres_s
        pre = proj_in + proj_res + self.b
        self._x = ((1.0 - self.cfg.leak_rate) * self._x
                   + self.cfg.leak_rate * np.tanh(pre)).astype(np.float32)
        feat = np.concatenate([self._x, [1.0]]).astype(np.float32)
        return (self.W_out_q.astype(np.float32) @ feat) * self.W_out_s

    def act(self, obs, info=None):
        return np.clip(self.step(np.asarray(obs, dtype=np.float32)), -1.0, 1.0)


def quantize_policy(rc: RCPolicy) -> QuantRC:
    W_in_q, W_in_s = quantize_sym_int8(rc.W_in)
    Wres = rc.W_res.tocsr()
    Wres_q, Wres_s = quantize_sym_int8(Wres.data)
    W_out_q, W_out_s = quantize_sym_int8(rc.W_out)
    q = QuantRC(cfg=rc.cfg,
                W_in_q=W_in_q, W_in_s=W_in_s,
                Wres_data_q=Wres_q, Wres_indices=Wres.indices.astype(np.int16),
                Wres_indptr=Wres.indptr.astype(np.int32), Wres_s=Wres_s,
                b=rc.b.astype(np.float32),
                W_out_q=W_out_q, W_out_s=W_out_s)
    q.reset_state()
    return q


# ============================================================================
# 5) 온디바이스 추론 PoC — MAC / 메모리 / 지연
# ============================================================================
def count_macs(rc: RCPolicy) -> Dict:
    """표 2-8 정합 MAC 카운트(실제 행렬에서 산출)."""
    nnz = rc.n_res_nnz()
    mac_res = nnz                                 # W_res·x : 비영요소 1개당 1 MAC
    mac_in = rc.cfg.n_in * rc.cfg.n_reservoir     # W_in·u
    mac_out = (rc.cfg.n_reservoir + 1) * rc.cfg.n_out  # W_out·[x;1]
    total = mac_res + mac_in + mac_out
    return dict(reservoir_update=mac_res, input_projection=mac_in,
                output=mac_out, tanh_activations=rc.cfg.n_reservoir, total_mac=total)


def memory_footprint(rc: RCPolicy) -> Dict:
    """배포 메모리(byte). 표 2-7(AI 모델 100KB 예산) 대비.
       두 표현 비교: dense-INT8(보고서 보수적 가정) vs sparse-CSR-INT8(최적화)."""
    n = rc.cfg.n_reservoir
    nnz = rc.n_res_nnz()
    # sparse CSR int8 표현
    wres_sparse = nnz * 1 + nnz * 2 + (n + 1) * 4   # data(int8)+col(int16)+rowptr(int32)
    wres_dense = n * n * 1                          # 200×200 INT8 = 40,000 (보고서 ~40KB)
    w_in = n * rc.cfg.n_in * 1                       # int8
    w_out = (n + 1) * rc.cfg.n_out * 1              # int8
    bias = n * 4                                     # float32(소량)
    meta = 64                                        # scale/헤더
    total_sparse = wres_sparse + w_in + w_out + bias + meta
    total_dense = wres_dense + w_in + w_out + bias + meta
    return dict(
        W_res_sparse_csr_int8=wres_sparse, W_res_dense_int8=wres_dense,
        W_in_int8=w_in, W_out_int8=w_out, bias_fp32=bias, meta=meta,
        total_sparse_bytes=total_sparse, total_dense_bytes=total_dense,
        budget_bytes=100 * 1024, nnz=nnz)


def benchmark_host_latency(step_fn: Callable[[np.ndarray], np.ndarray],
                           n_iter: int = 5000, warmup: int = 200) -> Dict:
    """호스트(numpy) 단일 스텝 추론 지연 — '상대 sanity check' 전용(절대 보드시간 아님)."""
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, size=N_STATE).astype(np.float32)
    for _ in range(warmup):
        step_fn(u)
    ts = np.empty(n_iter)
    for i in range(n_iter):
        u = rng.uniform(-1, 1, size=N_STATE).astype(np.float32)
        t0 = time.perf_counter(); step_fn(u); ts[i] = time.perf_counter() - t0
    ts_us = ts * 1e6
    return dict(mean_us=float(ts_us.mean()), p50_us=float(np.percentile(ts_us, 50)),
                p99_us=float(np.percentile(ts_us, 99)), n_iter=n_iter)


def estimate_board_latency(macs: int, n_act: int, model_bytes: int,
                           npu_tops: float = 0.6e12,   # STM32N6 Neural-ART 0.6 TOPS
                           npu_util: float = 0.15,     # 초소형 워크로드 → 낮은 가동률
                           call_overhead_us: float = 250.0,  # NPU 호출/드라이버 오버헤드
                           tanh_lut_ns: float = 6.0,   # 노드당 LUT 활성화
                           mem_bw_GBps: float = 2.0,    # 유효 메모리 대역폭
                           preprocess_us: float = 120.0  # ADC DMA+필터+정규화
                           ) -> Dict:
    """EV 보드 추론 지연 '엔지니어링 추정'(표 2-8 0.3~0.7ms 재현).
       ※ 모든 계수는 가정값이며, 2단계 M3에서 GPIO 토글 실측으로 대체해야 함."""
    t_compute_us = (2 * macs) / (npu_tops * npu_util) * 1e6   # MAC→FLOP(×2)
    t_act_us = n_act * tanh_lut_ns / 1e3
    t_mem_us = model_bytes / (mem_bw_GBps * 1e9) * 1e6
    typical = call_overhead_us + t_compute_us + t_act_us + t_mem_us + preprocess_us
    # 보수적(가동률·오버헤드 악화) 상한
    conservative = (call_overhead_us * 1.6 + t_compute_us * 3
                    + t_act_us + t_mem_us + preprocess_us * 1.4)
    target_us = 1000.0
    return dict(
        compute_us=t_compute_us, activation_us=t_act_us, memory_us=t_mem_us,
        overhead_us=call_overhead_us, preprocess_us=preprocess_us,
        typical_us=typical, conservative_us=conservative,
        target_us=target_us, margin_typical_pct=100.0 * (target_us - typical) / target_us,
        margin_conservative_pct=100.0 * (target_us - conservative) / target_us,
        assumptions=dict(npu_tops=npu_tops, npu_util=npu_util,
                         call_overhead_us=call_overhead_us, tanh_lut_ns=tanh_lut_ns,
                         mem_bw_GBps=mem_bw_GBps, preprocess_us=preprocess_us))


# ============================================================================
# 6) 폐루프 검증 — RC Student vs PPO Teacher
# ============================================================================
def closed_loop_eval(env, policy_fn, scenario, seed=7) -> Dict:
    if hasattr(policy_fn, "reset_state"):
        policy_fn.reset_state()
        fn = policy_fn.act
    else:
        fn = policy_fn
    log = _rollout_collect(env, fn, scenario=scenario, seed=seed)
    Ts = log["T_supply"]; Tset = log["T_set"]
    return dict(steps=len(log["t"]),
                rmse_c=float(np.sqrt(np.mean((Ts - Tset) ** 2))),
                in_band_pct=float(np.mean(np.abs(Ts - Tset) <= 3.0) * 100),
                cop=float(np.mean(log["COP"])), p_high_max=float(np.max(log["P_high"])),
                Ts=Ts)


def action_agreement(env, rc, teacher_predict, scenario, seed=7) -> float:
    """동일 상태 궤적에서 Teacher와 RC(float) 행동의 RMSE(정규화 공간)."""
    log = _rollout_collect(env, lambda o, i=None: teacher_predict(o),
                           scenario=scenario, seed=seed)
    U = log["obs"]; Yt = log["act"]
    rc.reset_state()
    Yr = np.array([rc.act(u) for u in U], dtype=np.float32)
    return float(np.sqrt(np.mean((Yt - Yr) ** 2)))


# ============================================================================
# 7) 저장 / 요약
# ============================================================================
def save_rc(rc: RCPolicy, q: QuantRC, path: str):
    """배포용 npz: sparse W_res(CSR int8) + W_in/W_out int8 + scale + config."""
    np.savez_compressed(
        path,
        cfg=json.dumps(asdict(rc.cfg)),
        W_in_q=q.W_in_q, W_in_s=q.W_in_s,
        Wres_data_q=q.Wres_data_q, Wres_indices=q.Wres_indices,
        Wres_indptr=q.Wres_indptr, Wres_s=q.Wres_s, bias=q.b,
        W_out_q=q.W_out_q, W_out_s=q.W_out_s)


def write_deploy_summary(path, macs, mem, host_float, host_int8, board, agree, distill_info,
                         val_teacher, val_rc, val_rc_int8):
    L = []
    P = L.append
    P("=" * 74)
    P(" RS-2026-25530252  RC 증류 + 온디바이스 추론 PoC 요약 (대외비)")
    P("=" * 74)
    P("[증류] 학습 샘플 %d, 에피소드 %d, GCV λ*=%.1e, 행동 RMSE(train)=%.4f, 유효DOF=%.1f"
      % (distill_info["n_samples"], distill_info["episodes"], distill_info["best_lambda"],
         distill_info["train_action_rmse"], distill_info["eff_dof"]))
    P("")
    P("[MAC] reservoir=%d  input=%d  output=%d  tanh=%d  → 합계=%d MAC (표 2-8 ~7,200)"
      % (macs["reservoir_update"], macs["input_projection"], macs["output"],
         macs["tanh_activations"], macs["total_mac"]))
    P("")
    P("[메모리] sparse-CSR-INT8 = %.1f KB  |  dense-INT8 = %.1f KB  |  예산 100KB"
      % (mem["total_sparse_bytes"] / 1024, mem["total_dense_bytes"] / 1024))
    P("         (W_res sparse %.1fKB / W_in %.1fKB / W_out %.2fKB / bias %.2fKB, nnz=%d)"
      % (mem["W_res_sparse_csr_int8"] / 1024, mem["W_in_int8"] / 1024,
         mem["W_out_int8"] / 1024, mem["bias_fp32"] / 1024, mem["nnz"]))
    P("")
    P("[호스트 지연(참고)] float: mean %.2fus p99 %.2fus | int8: mean %.2fus p99 %.2fus"
      % (host_float["mean_us"], host_float["p99_us"],
         host_int8["mean_us"], host_int8["p99_us"]))
    P("   ※ 호스트 numpy 시간은 상대 참고치일 뿐 EV 보드 절대시간이 아님.")
    P("")
    P("[EV 보드 지연 추정] typical=%.0f us  conservative=%.0f us  (목표 1000us)"
      % (board["typical_us"], board["conservative_us"]))
    P("   마진: typical %.0f%%  / conservative %.0f%%  (보고서 표 2-8: 0.3~0.7ms, 마진≥30%%)"
      % (board["margin_typical_pct"], board["margin_conservative_pct"]))
    P("   분해: 오버헤드 %.0f + 연산 %.2f + 활성화 %.1f + 메모리 %.1f + 전처리 %.0f (us)"
      % (board["overhead_us"], board["compute_us"], board["activation_us"],
         board["memory_us"], board["preprocess_us"]))
    P("   ※ 계수는 가정값. 2단계 M3에서 STM32N6 GPIO 토글 실측으로 확정.")
    P("")
    P("[폐루프 검증]  (동일 시나리오/시드)")
    P("   Teacher   : RMSE %.2fC  band %.0f%%  COP %.2f  Phigh_max %.1f"
      % (val_teacher["rmse_c"], val_teacher["in_band_pct"], val_teacher["cop"], val_teacher["p_high_max"]))
    P("   RC(float) : RMSE %.2fC  band %.0f%%  COP %.2f  Phigh_max %.1f"
      % (val_rc["rmse_c"], val_rc["in_band_pct"], val_rc["cop"], val_rc["p_high_max"]))
    P("   RC(int8)  : RMSE %.2fC  band %.0f%%  COP %.2f  Phigh_max %.1f"
      % (val_rc_int8["rmse_c"], val_rc_int8["in_band_pct"], val_rc_int8["cop"], val_rc_int8["p_high_max"]))
    P("   행동 일치 RMSE(Teacher↔RC, 정규화공간) = %.4f" % agree)
    P("=" * 74)
    txt = "\n".join(L)
    with open(path, "w") as f:
        f.write(txt + "\n")
    return txt


# ============================================================================
# 7b) PoC 증빙 그림 (선택)
# ============================================================================
def generate_poc_figure(env, teacher_predict, rc, q, macs, mem, board,
                        outpath, scenario="SCN-101", seed=7):
    """3-패널 PoC 그림: (A) Teacher vs RC 폐루프 추종, (B) 보드 지연, (C) 메모리 예산."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        tms._set_korean_font()
    except Exception:
        pass
    # 데이터
    lt = _rollout_collect(env, lambda o, i=None: teacher_predict(o), scenario, seed)
    rc.reset_state(); lr = _rollout_collect(env, rc.act, scenario, seed)
    q.reset_state();  lq = _rollout_collect(env, q.act, scenario, seed)

    fig = plt.figure(figsize=(13.5, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.32)
    NAVY, RED, GRN, ORG = "#1f4e9c", "#b22222", "#2e8b57", "#d97706"

    # (A) 폐루프 추종
    ax = fig.add_subplot(gs[0, 0])
    ax.axhspan(22, 28, color="#9ecae1", alpha=0.25, label="목표 ±3℃")
    ax.axhline(25, color="#222", ls="--", lw=1, label="Setpoint")
    ax.plot(lt["t"], lt["T_supply"], color="#888", lw=2.4, label="PPO Teacher")
    ax.plot(lr["t"], lr["T_supply"], color=NAVY, lw=1.6, label="RC (float)")
    ax.plot(lq["t"], lq["T_supply"], color=RED, lw=1.4, ls="--", label="RC (INT8)")
    ax.set_xlabel("시간 [s]"); ax.set_ylabel("공급수온 T_supply [℃]")
    ax.set_title("(A) 폐루프 추종 — Teacher vs RC 증류", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)

    # (B) 보드 지연
    ax = fig.add_subplot(gs[0, 1])
    bars = ["typical", "conservative"]
    vals = [board["typical_us"], board["conservative_us"]]
    ax.bar(bars, vals, color=[GRN, ORG], width=0.6)
    ax.axhline(board["target_us"], color=RED, ls="--", lw=1.5, label="목표 1ms")
    for i, v in enumerate(vals):
        ax.text(i, v + 20, f"{v:.0f}µs", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("추론 지연 [µs]"); ax.set_ylim(0, 1100)
    ax.set_title(f"(B) EV 보드 추론 지연 추정\n({macs['total_mac']:,} MAC)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    # (C) 메모리 예산
    ax = fig.add_subplot(gs[0, 2])
    labels = ["sparse\nINT8", "dense\nINT8"]
    mvals = [mem["total_sparse_bytes"] / 1024, mem["total_dense_bytes"] / 1024]
    ax.bar(labels, mvals, color=[NAVY, "#7b9fd1"], width=0.6)
    ax.axhline(100, color=RED, ls="--", lw=1.5, label="예산 100KB")
    for i, v in enumerate(mvals):
        ax.text(i, v + 2, f"{v:.1f}KB", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("모델 크기 [KB]"); ax.set_ylim(0, 115)
    ax.set_title("(C) 온디바이스 메모리 footprint", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    fig.suptitle("RC 증류 + 온디바이스 추론 PoC (V0.1, surrogate 환경) — RS-2026-25530252",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return outpath


# ============================================================================
# 8) Teacher 로딩 (없으면 데모용 소형 학습)
# ============================================================================
def load_or_train_teacher(env, path: Optional[str], demo_steps: int = 30_000):
    from stable_baselines3 import PPO
    if path and os.path.exists(path):
        model = PPO.load(path)
        src = "loaded:%s" % path
    else:
        print("[teacher] '%s' 부재 → 데모용 소형 Teacher %d step 즉석 학습(PoC 배선 검증용)."
              % (path, demo_steps))
        model = tms.make_ppo(env, seed=0)
        model.learn(total_timesteps=demo_steps, progress_bar=False)
        src = "demo_trained:%dsteps" % demo_steps
    return (lambda o: model.predict(o, deterministic=True)[0]), src


# ============================================================================
# 9) main
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="PPO Teacher → RC 증류 + 온디바이스 추론 PoC")
    ap.add_argument("--teacher", default="ppo_long.zip", help="PPO Teacher .zip 경로")
    ap.add_argument("--episodes", type=int, default=24, help="Teacher 데이터 수집 에피소드 수")
    ap.add_argument("--outdir", default="rc_out")
    ap.add_argument("--seed", type=int, default=20260601)
    ap.add_argument("--demo-steps", type=int, default=30_000, help="teacher 부재 시 데모 학습량")
    ap.add_argument("--figure", action="store_true", help="PoC 증빙 그림 생성")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    env = tms.HybridCoolerTMSEnv(backend="surrogate", seed=args.seed)
    teacher_predict, src = load_or_train_teacher(env, args.teacher, args.demo_steps)
    print("[teacher] %s" % src)

    # (1) Teacher 데이터 수집
    ep_data = collect_teacher_data(env, teacher_predict, args.episodes, seed=args.seed)
    print("[collect] episodes=%d  total_steps=%d"
          % (len(ep_data), sum(u.shape[0] for u, _ in ep_data)))

    # (2)+(3) Reservoir 구성 & 증류(Ridge 폐형해)
    cfg = RCConfig(seed=args.seed)
    rc = RCPolicy(cfg)
    info = distill(rc, ep_data)
    print("[distill] λ*=%.1e  train_action_rmse=%.4f  eff_dof=%.1f"
          % (info["best_lambda"], info["train_action_rmse"], info["eff_dof"]))

    # (4) INT8 양자화
    q = quantize_policy(rc)

    # (5) 추론 PoC
    macs = count_macs(rc)
    mem = memory_footprint(rc)
    rc.reset_state(); host_float = benchmark_host_latency(rc.step_float)
    q.reset_state();  host_int8 = benchmark_host_latency(q.step)
    board = estimate_board_latency(macs["total_mac"], macs["tanh_activations"],
                                   mem["total_sparse_bytes"])

    # (6) 폐루프 검증
    scn = "SCN-101"
    val_teacher = closed_loop_eval(env, lambda o, i=None: teacher_predict(o), scn, seed=7)
    val_rc = closed_loop_eval(env, rc, scn, seed=7)
    val_rc_int8 = closed_loop_eval(env, q, scn, seed=7)
    agree = action_agreement(env, rc, teacher_predict, scn, seed=7)

    # 저장 & 요약
    save_rc(rc, q, os.path.join(args.outdir, "rc_student_int8.npz"))
    if args.figure:
        figp = generate_poc_figure(env, teacher_predict, rc, q, macs, mem, board,
                                   os.path.join(args.outdir, "rc_poc_figure.png"))
        print("[figure] %s" % figp)
    summary = write_deploy_summary(
        os.path.join(args.outdir, "rc_deploy_summary.txt"),
        macs, mem, host_float, host_int8, board, agree, info,
        val_teacher, val_rc, val_rc_int8)
    print("\n" + summary)
    print("\n[saved] %s, %s"
          % (os.path.join(args.outdir, "rc_student_int8.npz"),
             os.path.join(args.outdir, "rc_deploy_summary.txt")))


if __name__ == "__main__":
    main()
