RS-2026-25530252  RC(레저버 컴퓨팅) 추론기 — EV 보드 이식용 C 코드 (대외비)
================================================================================
파일:
  rc_model.h      모델 차원·상수·API 선언 (인터페이스)
  rc_infer.c      추론 커널 (순전파 30줄) — 파이썬 QuantRC.step 과 동일
  rc_weights.c    INT8 가중치 + self-check 정답벡터 (rc_student_int8.npz 자동생성)
  rc_selfcheck.c  self-check + 지연측정 main() (호스트/보드 공용)

[호스트 빌드 & 검증]
  gcc -O2 -o rc_selfcheck rc_selfcheck.c rc_infer.c rc_weights.c -lm
  ./rc_selfcheck         # → [self-check] ... PASS 확인

[보드(STM32N6)]
  - rc_model.h / rc_infer.c / rc_weights.c 를 CubeIDE 에 추가(알고리즘 무변경)
  - 컴파일 옵션 -DUSE_DWT, rc_selfcheck.c 의 stm32 헤더명·SYS_CLOCK_HZ 수정
  - DWT 사이클로 추론 best/worst 측정

자세한 절차는 'EV보드_탑재안내서_RC추론기.docx' 참조.
