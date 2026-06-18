#include "rc_display.h"

#include <stdio.h>
#include <string.h>

#include "main.h"

#define LCD_W 800U
#define LCD_H 480U
#define LCD_FB_ADDR 0x90000000U
#define LOG_LINES 4U
#define LOG_COLS 52U
#define LOG_Y 372U
#define LOG_LINE_H 24U

#define RK050HR18_HSYNC 4U
#define RK050HR18_HBP   8U
#define RK050HR18_HFP   8U
#define RK050HR18_VSYNC 4U
#define RK050HR18_VBP   8U
#define RK050HR18_VFP   8U

#define C_BLACK 0x0000U
#define C_WHITE 0xFFFFU
#define C_BLUE  0x01EBU
#define C_GREEN 0x07E0U
#define C_RED   0xF800U
#define C_GRAY  0x8410U
#define C_DARK  0x1082U

static volatile uint16_t *const fb = (volatile uint16_t *)LCD_FB_ADDR;
static int display_ready;
static char log_lines[LOG_LINES][LOG_COLS + 1U];
static uint32_t log_line;
static uint32_t log_col;
static uint32_t log_count;

static const uint8_t font_digits[10][5] = {
  {0x3e,0x51,0x49,0x45,0x3e}, {0x00,0x42,0x7f,0x40,0x00},
  {0x42,0x61,0x51,0x49,0x46}, {0x21,0x41,0x45,0x4b,0x31},
  {0x18,0x14,0x12,0x7f,0x10}, {0x27,0x45,0x45,0x45,0x39},
  {0x3c,0x4a,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03},
  {0x36,0x49,0x49,0x49,0x36}, {0x06,0x49,0x49,0x29,0x1e}
};

static const uint8_t font_upper[26][5] = {
  {0x7e,0x11,0x11,0x11,0x7e}, {0x7f,0x49,0x49,0x49,0x36},
  {0x3e,0x41,0x41,0x41,0x22}, {0x7f,0x41,0x41,0x22,0x1c},
  {0x7f,0x49,0x49,0x49,0x41}, {0x7f,0x09,0x09,0x09,0x01},
  {0x3e,0x41,0x49,0x49,0x7a}, {0x7f,0x08,0x08,0x08,0x7f},
  {0x00,0x41,0x7f,0x41,0x00}, {0x20,0x40,0x41,0x3f,0x01},
  {0x7f,0x08,0x14,0x22,0x41}, {0x7f,0x40,0x40,0x40,0x40},
  {0x7f,0x02,0x0c,0x02,0x7f}, {0x7f,0x04,0x08,0x10,0x7f},
  {0x3e,0x41,0x41,0x41,0x3e}, {0x7f,0x09,0x09,0x09,0x06},
  {0x3e,0x41,0x51,0x21,0x5e}, {0x7f,0x09,0x19,0x29,0x46},
  {0x46,0x49,0x49,0x49,0x31}, {0x01,0x01,0x7f,0x01,0x01},
  {0x3f,0x40,0x40,0x40,0x3f}, {0x1f,0x20,0x40,0x20,0x1f},
  {0x3f,0x40,0x38,0x40,0x3f}, {0x63,0x14,0x08,0x14,0x63},
  {0x07,0x08,0x70,0x08,0x07}, {0x61,0x51,0x49,0x45,0x43}
};

static const uint8_t *glyph_for(char ch)
{
  static const uint8_t colon[5] = {0x00,0x36,0x36,0x00,0x00};
  static const uint8_t dash[5]  = {0x08,0x08,0x08,0x08,0x08};
  static const uint8_t dot[5]   = {0x00,0x60,0x60,0x00,0x00};
  static const uint8_t slash[5] = {0x20,0x10,0x08,0x04,0x02};
  static const uint8_t space[5] = {0,0,0,0,0};

  if ((ch >= '0') && (ch <= '9')) return font_digits[ch - '0'];
  if ((ch >= 'a') && (ch <= 'z')) ch = (char)(ch - 'a' + 'A');
  if ((ch >= 'A') && (ch <= 'Z')) return font_upper[ch - 'A'];
  if (ch == ':') return colon;
  if (ch == '-') return dash;
  if (ch == '.') return dot;
  if (ch == '/') return slash;
  return space;
}

static void clean_cache(void)
{
  /* The framebuffer region is visible without a global cache clean on this setup.
     Keeping this as a no-op avoids faults while the external memory attributes
     are still being brought up under the debugger. */
}

static void fill_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint16_t color)
{
  for (uint32_t yy = y; yy < y + h && yy < LCD_H; ++yy)
  {
    for (uint32_t xx = x; xx < x + w && xx < LCD_W; ++xx)
    {
      fb[(yy * LCD_W) + xx] = color;
    }
  }
}

static void draw_char(uint32_t x, uint32_t y, char ch, uint16_t color, uint16_t bg, uint32_t scale)
{
  const uint8_t *g = glyph_for(ch);

  for (uint32_t col = 0; col < 5; ++col)
  {
    for (uint32_t row = 0; row < 7; ++row)
    {
      fill_rect(x + col * scale, y + row * scale, scale, scale,
                (g[col] & (1U << row)) ? color : bg);
    }
  }
  fill_rect(x + 5U * scale, y, scale, 7U * scale, bg);
}

static void draw_text(uint32_t x, uint32_t y, const char *s, uint16_t color, uint16_t bg, uint32_t scale)
{
  while (*s)
  {
    draw_char(x, y, *s++, color, bg, scale);
    x += 6U * scale;
  }
}

static void draw_header(void)
{
  fill_rect(0, 0, LCD_W, LCD_H, C_BLACK);
  fill_rect(0, 0, LCD_W, 72, C_BLUE);
  draw_text(28, 20, "RC INFER LATENCY", C_WHITE, C_BLUE, 4);
  fill_rect(0, 72, LCD_W, 2, C_GREEN);
}

static void show_line(uint32_t y, const char *label, const char *value, uint16_t color)
{
  fill_rect(28, y, 744, 38, C_BLACK);
  draw_text(28, y, label, C_GRAY, C_BLACK, 3);
  draw_text(250, y, value, color, C_BLACK, 3);
}

static char display_char(char ch)
{
  if ((ch >= 'a') && (ch <= 'z')) return (char)(ch - 'a' + 'A');
  if (((ch >= 'A') && (ch <= 'Z')) ||
      ((ch >= '0') && (ch <= '9')) ||
      (ch == ':') || (ch == '-') || (ch == '.') || (ch == '/') || (ch == ' '))
  {
    return ch;
  }
  return ' ';
}

static void render_log(void)
{
  if (!display_ready) return;

  fill_rect(28, LOG_Y, 744, LOG_LINES * LOG_LINE_H, C_BLACK);
  uint32_t visible = (log_count < LOG_LINES) ? log_count : LOG_LINES;
  uint32_t first = (log_count < LOG_LINES) ? 0U : ((log_line + 1U) % LOG_LINES);

  for (uint32_t i = 0; i < visible; ++i)
  {
    uint32_t idx = (first + i) % LOG_LINES;
    draw_text(28, LOG_Y + (i * LOG_LINE_H), log_lines[idx], C_GRAY, C_BLACK, 2);
  }
  clean_cache();
}

static void next_log_line(void)
{
  log_lines[log_line][log_col] = '\0';
  log_line = (log_line + 1U) % LOG_LINES;
  log_col = 0U;
  log_lines[log_line][0] = '\0';
  if (log_count < LOG_LINES)
  {
    ++log_count;
  }
}

static void ltdc_gpio_init(void)
{
  GPIO_InitTypeDef gpio = {0};

  __HAL_RCC_LTDC_CLK_ENABLE();
  __HAL_RCC_LTDC_FORCE_RESET();
  __HAL_RCC_LTDC_RELEASE_RESET();

  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOE_CLK_ENABLE();
  __HAL_RCC_GPIOG_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOQ_CLK_ENABLE();

  gpio.Mode = GPIO_MODE_AF_PP;
  gpio.Pull = GPIO_NOPULL;
  gpio.Speed = GPIO_SPEED_FREQ_HIGH;
  gpio.Alternate = GPIO_AF14_LCD;

  gpio.Pin = GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_2 | GPIO_PIN_7 | GPIO_PIN_8 | GPIO_PIN_15;
  HAL_GPIO_Init(GPIOA, &gpio);
  gpio.Pin = GPIO_PIN_2 | GPIO_PIN_4 | GPIO_PIN_11 | GPIO_PIN_12 | GPIO_PIN_13 | GPIO_PIN_14 | GPIO_PIN_15;
  HAL_GPIO_Init(GPIOB, &gpio);
  gpio.Pin = GPIO_PIN_8 | GPIO_PIN_9 | GPIO_PIN_15;
  HAL_GPIO_Init(GPIOD, &gpio);
  gpio.Pin = GPIO_PIN_11;
  HAL_GPIO_Init(GPIOE, &gpio);
  gpio.Pin = GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_6 | GPIO_PIN_8 | GPIO_PIN_11 | GPIO_PIN_12;
  HAL_GPIO_Init(GPIOG, &gpio);
  gpio.Pin = GPIO_PIN_3 | GPIO_PIN_4 | GPIO_PIN_6;
  HAL_GPIO_Init(GPIOH, &gpio);

  gpio.Mode = GPIO_MODE_OUTPUT_PP;
  gpio.Pull = GPIO_NOPULL;
  gpio.Speed = GPIO_SPEED_FREQ_HIGH;

  gpio.Pin = GPIO_PIN_1;
  HAL_GPIO_Init(GPIOE, &gpio);
  gpio.Pin = GPIO_PIN_3 | GPIO_PIN_6;
  HAL_GPIO_Init(GPIOQ, &gpio);
  gpio.Pin = GPIO_PIN_13;
  HAL_GPIO_Init(GPIOG, &gpio);

  HAL_GPIO_WritePin(GPIOE, GPIO_PIN_1, GPIO_PIN_RESET);
  HAL_Delay(2);
  HAL_GPIO_WritePin(GPIOE, GPIO_PIN_1, GPIO_PIN_SET);
  HAL_Delay(20);

  HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_3, GPIO_PIN_SET);
  HAL_GPIO_WritePin(GPIOG, GPIO_PIN_13, GPIO_PIN_SET);
  HAL_GPIO_WritePin(GPIOQ, GPIO_PIN_6, GPIO_PIN_SET);
}

static int ltdc_clock_config(void)
{
  RCC_PeriphCLKInitTypeDef clk = {0};

  clk.PeriphClockSelection = RCC_PERIPHCLK_LTDC;
  clk.LtdcClockSelection = RCC_LTDCCLKSOURCE_IC16;
  clk.ICSelection[RCC_IC16].ClockSelection = RCC_ICCLKSOURCE_PLL4;
  clk.ICSelection[RCC_IC16].ClockDivider = 4;
  return (HAL_RCCEx_PeriphCLKConfig(&clk) == HAL_OK) ? 0 : -1;
}

static void ltdc_register_init(void)
{
  LTDC_Layer_TypeDef *layer0 = (LTDC_Layer_TypeDef *)((uint32_t)LTDC + 0x100U);
  const uint32_t hsync = RK050HR18_HSYNC - 1U;
  const uint32_t hbp = RK050HR18_HSYNC + RK050HR18_HBP - 1U;
  const uint32_t active_w = RK050HR18_HSYNC + RK050HR18_HBP + LCD_W - 1U;
  const uint32_t total_w = RK050HR18_HSYNC + RK050HR18_HBP + LCD_W + RK050HR18_HFP - 1U;
  const uint32_t vsync = RK050HR18_VSYNC - 1U;
  const uint32_t vbp = RK050HR18_VSYNC + RK050HR18_VBP - 1U;
  const uint32_t active_h = RK050HR18_VSYNC + RK050HR18_VBP + LCD_H - 1U;
  const uint32_t total_h = RK050HR18_VSYNC + RK050HR18_VBP + LCD_H + RK050HR18_VFP - 1U;
  const uint32_t pitch = LCD_W * 2U;

  LTDC->GCR &= ~LTDC_GCR_LTDCEN;
  LTDC->SSCR = (hsync << 16) | vsync;
  LTDC->BPCR = (hbp << 16) | vbp;
  LTDC->AWCR = (active_w << 16) | active_h;
  LTDC->TWCR = (total_w << 16) | total_h;
  LTDC->GCR = 0U;
  LTDC->BCCR = 0U;
  LTDC->EDCR = 0U;

  layer0->CR = 0U;
  layer0->WHPCR = ((active_w) << 16) | (hbp + 1U);
  layer0->WVPCR = ((active_h) << 16) | (vbp + 1U);
  layer0->PFCR = 2U; /* RGB565 */
  layer0->CACR = 255U;
  layer0->DCCR = 0U;
  layer0->BFCR = (6U << 8) | 7U;
  layer0->CFBAR = LCD_FB_ADDR;
  layer0->CFBLR = (pitch << 16) | (pitch + 7U);
  layer0->CFBLNR = LCD_H;
  layer0->CR = LTDC_LxCR_LEN;

  LTDC->SRCR = LTDC_SRCR_IMR;
  LTDC->GCR |= LTDC_GCR_LTDCEN;
}

int rc_display_init(void)
{
  printf("LCD step: clock\r\n");
  if (ltdc_clock_config() != 0)
  {
    return -1;
  }

  printf("LCD step: gpio\r\n");
  ltdc_gpio_init();
  printf("LCD step: ltdc\r\n");
  ltdc_register_init();
  printf("LCD step: fb\r\n");
  display_ready = 1;
  draw_header();
  rc_display_boot("LCD OK");
  render_log();
  printf("LCD step: done\r\n");
  return 0;
}

void rc_display_boot(const char *stage)
{
  if (!display_ready) return;
  show_line(104, "STATE", stage, C_GREEN);
  clean_cache();
}

void rc_display_selfcheck(int pass, uint32_t maxerr_ppm)
{
  char buf[40];

  if (!display_ready) return;
  snprintf(buf, sizeof(buf), "%s %lu PPM", pass ? "PASS" : "FAIL", (unsigned long)maxerr_ppm);
  show_line(160, "SELF", buf, pass ? C_GREEN : C_RED);
  clean_cache();
}

void rc_display_latency(const char *timestamp,
                        uint32_t best_us, uint32_t mean_us, uint32_t worst_us,
                        uint32_t best_cycles, uint32_t mean_cycles, uint32_t worst_cycles)
{
  char buf[48];

  if (!display_ready) return;
  show_line(104, "TIME", timestamp, C_GREEN);
  snprintf(buf, sizeof(buf), "%lu US %lu CYC", (unsigned long)best_us, (unsigned long)best_cycles);
  show_line(216, "BEST", buf, C_WHITE);
  snprintf(buf, sizeof(buf), "%lu US %lu CYC", (unsigned long)mean_us, (unsigned long)mean_cycles);
  show_line(272, "MEAN", buf, C_WHITE);
  snprintf(buf, sizeof(buf), "%lu US %lu CYC", (unsigned long)worst_us, (unsigned long)worst_cycles);
  show_line(328, "WORST", buf, C_WHITE);
  fill_rect(28, 410, 744, 24, C_DARK);
  clean_cache();
}

void rc_display_log_text(const char *text, uint32_t len)
{
  for (uint32_t i = 0; i < len; ++i)
  {
    char ch = text[i];

    if (ch == '\r')
    {
      continue;
    }
    if (ch == '\n')
    {
      next_log_line();
      continue;
    }
    if (log_col >= LOG_COLS)
    {
      next_log_line();
    }

    log_lines[log_line][log_col++] = display_char(ch);
    log_lines[log_line][log_col] = '\0';
  }

  render_log();
}
