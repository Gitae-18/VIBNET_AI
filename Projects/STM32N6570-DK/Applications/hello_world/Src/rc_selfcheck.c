/* ============================================================================
 * rc_selfcheck.c  —  ① 정확도 self-check  ② 추론 지연 측정
 * ----------------------------------------------------------------------------
 * [호스트(PC)]  gcc 로 그대로 빌드/실행 → self-check PASS 확인 + 참고 지연.
 *     gcc -O2 -o rc_selfcheck rc_selfcheck.c rc_infer.c rc_weights.c -lm
 *     ./rc_selfcheck
 *
 * [STM32 보드]  같은 .c 3개를 CubeIDE 프로젝트에 추가하고,
 *     - 컴파일 옵션에 -DUSE_DWT 추가(또는 아래 매크로 정의),
 *     - stm32xxxx.h 헤더명과 SystemCoreClock 값을 보드에 맞게 수정,
 *     - main() 호출 위치를 보드 main 으로 옮기면 DWT 사이클로 지연 측정.
 * ========================================================================== */
#include "rc_model.h"
#include <stdio.h>
#include <math.h>
#include <stdint.h>

/* ------------------------------------------------------------------ 타이밍 */
#if defined(USE_DWT)
  /* === STM32 보드 경로 : DWT 사이클 카운터 ===
   * 실제 보드 HAL 헤더로 교체(예: "stm32n6xx.h").
   * us 환산: cycles / (SystemCoreClock / 1e6).  STM32N6 예: 800 MHz. */
  #include "stm32n6xx.h"
  #ifndef SYS_CLOCK_HZ
  #define SYS_CLOCK_HZ 800000000UL
  #endif
  static inline void dwt_init(void){
      CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
      DWT->LAR = 0xC5ACCE55;            /* 일부 코어에서 필요(lock 해제) */
      DWT->CYCCNT = 0;
      DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  }
  static inline uint32_t dwt_cyc(void){ return DWT->CYCCNT; }
#else
  /* === 호스트(PC) 경로 : clock_gettime (ns) — 빌드/검증용 === */
  #include <time.h>
  static struct timespec _t0;
  static inline void   host_start(void){ clock_gettime(CLOCK_MONOTONIC, &_t0); }
  static inline double host_us(void){
      struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
      return (t1.tv_sec - _t0.tv_sec) * 1e6 + (t1.tv_nsec - _t0.tv_nsec) / 1e3;
  }
#endif

#if defined(RC_SELFCHECK_STANDALONE)
int main(void)
{
    float a[RC_N_OUT];

    /* ===== (1) Self-check : C 출력이 Python 기준과 일치하는가? ============ */
    rc_reset();
    double maxerr = 0.0;
    for (int t = 0; t < rc_test_steps; ++t) {
        rc_infer(rc_test_u[t], a);
        for (int o = 0; o < RC_N_OUT; ++o) {
            double e = fabs((double)a[o] - (double)rc_test_a[t][o]);
            if (e > maxerr) maxerr = e;
        }
    }
    const double TOL = 5e-3;   /* 정규화 행동(±1) 기준 허용오차 */
    printf("[self-check] steps=%d  max|C - Python| = %.6f  (tol=%.0e)  ->  %s\n",
           rc_test_steps, maxerr, TOL, (maxerr <= TOL) ? "PASS" : "FAIL");

    /* ===== (2) 추론 지연 측정 =========================================== */
#if defined(USE_DWT)
    /* --- 보드: DWT 사이클로 단일 추론 best/worst 측정 --- */
    dwt_init();
    rc_reset();
    for (int i = 0; i < 100; ++i) rc_infer(rc_test_u[i % rc_test_steps], a); /* 워밍업 */
    uint32_t best = 0xFFFFFFFFu, worst = 0u;
    for (int i = 0; i < 1000; ++i) {
        uint32_t c0 = dwt_cyc();
        rc_infer(rc_test_u[i % rc_test_steps], a);
        uint32_t c1 = dwt_cyc();
        uint32_t d = c1 - c0;
        if (d < best)  best  = d;
        if (d > worst) worst = d;
    }
    double us_best  = (double)best  / (SYS_CLOCK_HZ / 1e6);
    double us_worst = (double)worst / (SYS_CLOCK_HZ / 1e6);
    printf("[latency/board] best = %lu cyc (%.3f us) | worst = %lu cyc (%.3f us) "
           "@ %lu Hz\n", (unsigned long)best, us_best,
           (unsigned long)worst, us_worst, (unsigned long)SYS_CLOCK_HZ);
    printf("                목표 1000us 대비 마진(worst) = %.0f%%\n",
           100.0 * (1000.0 - us_worst) / 1000.0);
#else
    /* --- 호스트: 평균 추론시간(참고치. 보드 절대시간 아님) --- */
    const int ITER = 200000;
    rc_reset();
    for (int i = 0; i < 2000; ++i) rc_infer(rc_test_u[i % rc_test_steps], a); /* 워밍업 */
    rc_reset();
    host_start();
    for (int i = 0; i < ITER; ++i) rc_infer(rc_test_u[i % rc_test_steps], a);
    double mean_us = host_us() / ITER;
    printf("[latency/host] %d iters, mean = %.4f us/inference\n", ITER, mean_us);
    printf("                ※ 호스트(PC) 시간은 상대 참고치입니다. EV 보드 절대 지연은\n");
    printf("                  -DUSE_DWT 로 빌드해 DWT 사이클 측정으로 확정하세요.\n");
#endif
    return 0;
}
#endif /* RC_SELFCHECK_STANDALONE */
