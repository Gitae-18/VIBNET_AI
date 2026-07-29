/* ============================================================================
 * rc_infer.c  —  RC 추론 커널 (단일 제어스텝 순전파)
 * 파이썬 tms_rc_distill.py 의 QuantRC.step() 과 동일한 수식/연산순서.
 * 의존성: 표준 math 라이브러리(tanhf)만. (NPU/외부 라이브러리 불필요)
 * ----------------------------------------------------------------------------
 *   pre = (W_in · u)·s_in  +  (W_res · x)·s_res  +  b
 *   x   = (1-leak)·x + leak·tanh(pre)            (누설적분, 상태 보존)
 *   a   = (W_out · [x;1])·s_out                  (선형 readout, [-1,1] 클리핑)
 * ========================================================================== */
#include "rc_model.h"
#include <math.h>

/* 레저버 상태 — 제어주기 간 유지(stateful). 보드 RAM 상주(200×4B = 800B). */
static float rc_x[RC_N_RES];

void rc_reset(void)
{
    for (int i = 0; i < RC_N_RES; ++i) rc_x[i] = 0.0f;
}

void rc_infer(const float u[RC_N_IN], float a[RC_N_OUT])
{
    float pre[RC_N_RES];

    /* (1) 레저버 갱신 입력 pre[] — '이전' 상태 rc_x 를 사용해 모두 먼저 계산 */
    for (int i = 0; i < RC_N_RES; ++i) {
        const int8_t *wi = &rc_W_in[i * RC_N_IN];
        float s_in = 0.0f;
        for (int j = 0; j < RC_N_IN; ++j)
            s_in += (float)wi[j] * u[j];

        const int8_t *wr = &rc_W_res[i * RC_N_RES];
        float s_res = 0.0f;
        for (int k = 0; k < RC_N_RES; ++k)
            s_res += (float)wr[k] * rc_x[k];

        pre[i] = s_in * rc_W_in_scale + s_res * rc_W_res_scale + rc_bias[i];
    }

    /* (2) 누설적분 + tanh 활성화로 상태 업데이트 */
    for (int i = 0; i < RC_N_RES; ++i)
        rc_x[i] = (1.0f - RC_LEAK) * rc_x[i] + RC_LEAK * tanhf(pre[i]);

    /* (3) 선형 readout → 행동, 안전을 위해 [-1,1] 클리핑 */
    for (int o = 0; o < RC_N_OUT; ++o) {
        const int8_t *wo = &rc_W_out[o * (RC_N_RES + 1)];
        float acc = 0.0f;
        for (int k = 0; k < RC_N_RES; ++k)
            acc += (float)wo[k] * rc_x[k];
        acc += (float)wo[RC_N_RES] * 1.0f;        /* bias 항 ([x;1] 의 1) */

        float v = acc * rc_W_out_scale;
        if (v >  1.0f) v =  1.0f;
        if (v < -1.0f) v = -1.0f;
        a[o] = v;
    }
}
