#ifndef RC_DISPLAY_H
#define RC_DISPLAY_H

#include <stdint.h>

int rc_display_init(void);
void rc_display_boot(const char *stage);
void rc_display_selfcheck(int pass, uint32_t maxerr_ppm);
void rc_display_latency(const char *timestamp,
                        uint32_t best_us, uint32_t mean_us, uint32_t worst_us,
                        uint32_t best_cycles, uint32_t mean_cycles, uint32_t worst_cycles);
void rc_display_log_text(const char *text, uint32_t len);

#endif /* RC_DISPLAY_H */
