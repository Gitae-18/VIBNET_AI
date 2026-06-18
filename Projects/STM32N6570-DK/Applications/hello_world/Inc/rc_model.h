/* ============================================================================
 * rc_model.h  —  RS-2026-25530252  RC(레저버 컴퓨팅) 온디바이스 추론 모델
 * 강화학습 및 레저버 컴퓨팅 융합 기반 적응형 TMS 온디바이스 AI 제어기 / 대외비
 * ----------------------------------------------------------------------------
 * 이 헤더가 보드에 올라가는 "추론 모델"의 인터페이스 전부입니다.
 * 학습/증류(파이썬 tms_ppo_v0_1.py, tms_rc_distill.py)는 PC/서버에서 끝나고,
 * 그 결과인 가중치만 rc_weights.c 로 내보내져 여기에 연결됩니다.
 * ========================================================================== */
#ifndef RC_MODEL_H
#define RC_MODEL_H
#include <stdint.h>

/* ---- 모델 차원/상수 (보고서 표 2-6) ------------------------------------- */
#define RC_N_IN    12     /* 상태(관측) 차원  : 정규화된 12D 센서 상태       */
#define RC_N_RES   200    /* 레저버 노드 수    : 200                          */
#define RC_N_OUT   4      /* 행동 차원         : 압축기/EXV/팬/펌프 (정규화)   */
#define RC_LEAK    0.30f  /* 누설적분 계수 leak: 0.30                          */

/* ---- 가중치 (rc_weights.c, rc_student_int8.npz 에서 자동 생성) ----------- */
extern const int8_t rc_W_in [RC_N_RES * RC_N_IN];          /* [res][in]  row-major  */
extern const float  rc_W_in_scale;                         /* INT8 → 실수 복원 스케일 */
extern const int8_t rc_W_res[RC_N_RES * RC_N_RES];         /* [res][res] dense       */
extern const float  rc_W_res_scale;
extern const float  rc_bias [RC_N_RES];
extern const int8_t rc_W_out[RC_N_OUT * (RC_N_RES + 1)];   /* [out][res+1], 끝열=bias */
extern const float  rc_W_out_scale;

/* ---- self-check 골든 벡터 (rc_weights.c) -------------------------------- */
extern const int    rc_test_steps;
extern const float  rc_test_u[][RC_N_IN];   /* 입력 시퀀스                  */
extern const float  rc_test_a[][RC_N_OUT];  /* Python 기준 출력(정답)        */

/* ---- 추론 API ----------------------------------------------------------- */
/* rc_reset() : 레저버 내부 상태 x 를 0 으로 초기화.
 *   - 부팅 시 1회, 그리고 PID Fallback 등으로 AI 제어가 재개될 때 호출.       */
void rc_reset(void);

/* rc_infer() : 제어 1주기당 1회 호출. 정규화 상태 u(12) → 정규화 행동 a(4).
 *   ※ 레저버는 '상태 보존형(stateful)'이라 내부 x 가 주기 간 유지됨.
 *      즉 매 호출이 직전 호출 결과에 의존 — 순수 함수가 아님에 유의.          */
void rc_infer(const float u[RC_N_IN], float a[RC_N_OUT]);

#endif /* RC_MODEL_H */
