  /**
  ******************************************************************************
  * @file    main.c
  * @author  GPM/AIS Application Team
  * @brief   Entry point for AI Validation application
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2023 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */

/* Includes ------------------------------------------------------------------*/

#include <stdio.h>
#include <stdint.h>

#include "app_config.h"
#include "uart.h"
#include "main.h"
#include "misc_toolbox.h"
#include "rc_display.h"
#include "rc_model.h"
/* Private typedef -----------------------------------------------------------*/
/* Private define ------------------------------------------------------------*/
#define RC_LATENCY_WARMUP_ITERS 100
#define RC_LATENCY_MEASURE_ITERS 1000
/* Private macro -------------------------------------------------------------*/
/* Private variables ---------------------------------------------------------*/
static uint32_t t_init;
static uint32_t t_out;
static uint32_t cpu_clock_hz;
static int ext_ram_status;
static int ext_nor_status;
static int time_is_set;
static uint32_t time_set_tick_ms;
static int time_year;
static int time_month;
static int time_day;
static int time_hour;
static int time_min;
static int time_sec;
/* Private function prototypes -----------------------------------------------*/
void time_in(void);
uint32_t time_out(void);
static uint32_t cycles_to_us(uint32_t cycles);
static void rc_run_selfcheck(void);
static void rc_run_latency_benchmark(void);
static void time_sync_poll(uint32_t wait_ms);
static void format_timestamp(char *buf, uint32_t len);
#ifdef  USE_FULL_ASSERT
  void assert_failed(uint8_t* file, uint32_t line);
#endif
/* Private functions ---------------------------------------------------------*/
void init_dwt()
{
    /* Enable Trace */
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;

  /* Reset Cycle Counter and Event Counters */
  ARM_PMU_CYCCNT_Reset();

  /* Enable Cycle Counter */
  ARM_PMU_CNTR_Enable(PMU_CNTENSET_CCNTR_ENABLE_Msk);

  /* Enable the PMU */
  ARM_PMU_Enable();
}

void time_in(void)
{
  ARM_PMU_CYCCNT_Reset();
  t_init = ARM_PMU_Get_CCNTR();
}

uint32_t time_out(void)
{
  t_out = ARM_PMU_Get_CCNTR();
  return (t_out - t_init);
}

static uint32_t cycles_to_us(uint32_t cycles)
{
  return (uint32_t)((((uint64_t)cycles * 1000000ULL) + (cpu_clock_hz / 2U)) / cpu_clock_hz);
}

extern UART_HandleTypeDef UartHandle;
extern UART_HandleTypeDef UartHandle2;
extern int UartHandleReady;
extern int UartHandle2Ready;

static int is_leap_year(int year)
{
  return (((year % 4) == 0) && (((year % 100) != 0) || ((year % 400) == 0)));
}

static int days_in_month(int year, int month)
{
  static const int days[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
  if (month == 2 && is_leap_year(year))
  {
    return 29;
  }
  return days[month - 1];
}

static int parse_time_command(const char *line)
{
  int year, month, day, hour, min, sec;

  if (sscanf(line, "TIME %d-%d-%d %d:%d:%d", &year, &month, &day, &hour, &min, &sec) != 6)
  {
    return 0;
  }
  if ((year < 2020) || (month < 1) || (month > 12) ||
      (day < 1) || (day > days_in_month(year, month)) ||
      (hour < 0) || (hour > 23) || (min < 0) || (min > 59) ||
      (sec < 0) || (sec > 59))
  {
    return 0;
  }

  time_year = year;
  time_month = month;
  time_day = day;
  time_hour = hour;
  time_min = min;
  time_sec = sec;
  time_set_tick_ms = HAL_GetTick();
  time_is_set = 1;
  return 1;
}

static int uart_try_get_char(uint8_t *ch)
{
  if (UartHandleReady && HAL_UART_Receive(&UartHandle, ch, 1, 1) == HAL_OK)
  {
    return 1;
  }
  if (UartHandle2Ready && HAL_UART_Receive(&UartHandle2, ch, 1, 1) == HAL_OK)
  {
    return 1;
  }
  return 0;
}

static void time_sync_poll(uint32_t wait_ms)
{
  static char line[40];
  static uint32_t pos;
  uint32_t start = HAL_GetTick();

  do
  {
    uint8_t ch;
    if (uart_try_get_char(&ch))
    {
      if ((ch == '\r') || (ch == '\n'))
      {
        if (pos > 0U)
        {
          line[pos] = '\0';
          if (parse_time_command(line))
          {
            printf("Time sync OK: %s KST\r\n", line + 5);
          }
          else
          {
            printf("Time sync ignored: %s\r\n", line);
          }
          pos = 0U;
        }
      }
      else if (pos < (sizeof(line) - 1U))
      {
        line[pos++] = (char)ch;
      }
      else
      {
        pos = 0U;
      }
    }
  } while ((wait_ms != 0U) && ((HAL_GetTick() - start) < wait_ms));
}

static void format_timestamp(char *buf, uint32_t len)
{
  if (!time_is_set)
  {
    uint32_t ms = HAL_GetTick();
    snprintf(buf, len, "UP %lu.%03lu S",
             (unsigned long)(ms / 1000U),
             (unsigned long)(ms % 1000U));
    return;
  }

  uint32_t elapsed_ms = HAL_GetTick() - time_set_tick_ms;
  uint32_t add_sec = elapsed_ms / 1000U;
  uint32_t ms = elapsed_ms % 1000U;
  int year = time_year;
  int month = time_month;
  int day = time_day;
  int hour = time_hour;
  int min = time_min;
  int sec = time_sec + (int)add_sec;

  while (sec >= 60)
  {
    sec -= 60;
    ++min;
  }
  while (min >= 60)
  {
    min -= 60;
    ++hour;
  }
  while (hour >= 24)
  {
    hour -= 24;
    ++day;
  }
  while (day > days_in_month(year, month))
  {
    day -= days_in_month(year, month);
    ++month;
    if (month > 12)
    {
      month = 1;
      ++year;
    }
  }

  snprintf(buf, len, "%04d-%02d-%02d %02d:%02d:%02d.%03lu KST",
           year, month, day, hour, min, sec, (unsigned long)ms);
}

static void rc_run_selfcheck(void)
{
  float a[RC_N_OUT];
  float maxerr = 0.0f;

  rc_reset();
  for (int t = 0; t < rc_test_steps; ++t)
  {
    rc_infer(rc_test_u[t], a);
    for (int o = 0; o < RC_N_OUT; ++o)
    {
      float err = a[o] - rc_test_a[t][o];
      if (err < 0.0f)
      {
        err = -err;
      }
      if (err > maxerr)
      {
        maxerr = err;
      }
    }
  }

  const uint32_t maxerr_u = (uint32_t)(maxerr * 1000000.0f);
  printf("[RC self-check] steps=%d max_error=%lu ppm tol=5000 ppm -> %s\r\n",
         rc_test_steps,
         (unsigned long)maxerr_u,
         (maxerr <= 5.0e-3f) ? "PASS" : "FAIL");
  rc_display_selfcheck(maxerr <= 5.0e-3f, maxerr_u);
}

static void rc_run_latency_benchmark(void)
{
  float a[RC_N_OUT];
  uint32_t best = 0xFFFFFFFFU;
  uint32_t worst = 0U;
  uint64_t total = 0ULL;

  rc_reset();
  for (int i = 0; i < RC_LATENCY_WARMUP_ITERS; ++i)
  {
    rc_infer(rc_test_u[i % rc_test_steps], a);
  }

  for (int i = 0; i < RC_LATENCY_MEASURE_ITERS; ++i)
  {
    time_in();
    rc_infer(rc_test_u[i % rc_test_steps], a);
    uint32_t cycles = time_out();

    if (cycles < best)
    {
      best = cycles;
    }
    if (cycles > worst)
    {
      worst = cycles;
    }
    total += cycles;
  }

  uint32_t mean = (uint32_t)(total / RC_LATENCY_MEASURE_ITERS);
  char timestamp[32];
  format_timestamp(timestamp, sizeof(timestamp));
  printf("[RC latency] t=%s n=%d best=%lu us (%lu cyc), mean=%lu us (%lu cyc), worst=%lu us (%lu cyc)\r\n",
         timestamp,
         RC_LATENCY_MEASURE_ITERS,
         (unsigned long)cycles_to_us(best),
         (unsigned long)best,
         (unsigned long)cycles_to_us(mean),
         (unsigned long)mean,
         (unsigned long)cycles_to_us(worst),
         (unsigned long)worst);
  rc_display_latency(timestamp,
                     cycles_to_us(best), cycles_to_us(mean), cycles_to_us(worst),
                     best, mean, worst);
}

static void init_external_memories(void)
{
  ext_ram_status = 0;
  ext_nor_status = 0;

#if defined(USE_EXTERNAL_MEMORY_DEVICES) && USE_EXTERNAL_MEMORY_DEVICES == 1
  BSP_XSPI_NOR_Init_t Flash;
  
#if (NUCLEO_N6_CONFIG == 0)
  if (BSP_XSPI_RAM_Init(0) != BSP_ERROR_NONE)
  {
    ext_ram_status = -1;
    return;
  }
  if (BSP_XSPI_RAM_EnableMemoryMappedMode(0) != BSP_ERROR_NONE)
  {
    ext_ram_status = -2;
    return;
  }
  /* Configure the memory in octal DTR */
  Flash.InterfaceMode = MX66UW1G45G_OPI_MODE;
  Flash.TransferRate = MX66UW1G45G_DTR_TRANSFER;
#else
  Flash.InterfaceMode = MX25UM51245G_OPI_MODE;
  Flash.TransferRate = MX25UM51245G_DTR_TRANSFER;
#endif
  
  if (BSP_XSPI_NOR_Init(0, &Flash) != BSP_ERROR_NONE)
  {
    ext_nor_status = -3;
    return;
  }
  if (BSP_XSPI_NOR_EnableMemoryMappedMode(0) != BSP_ERROR_NONE)
  {
    ext_nor_status = -4;
    return;
  }
#endif 
}

#ifdef  USE_FULL_ASSERT

/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t* file, uint32_t line)
{
  /* Prevent unused argument(s) compilation warning */
  UNUSED(file);
  UNUSED(line);

  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  printf("FAIL on file %s on line %lu\r\n", file, (unsigned long)line);
  __BKPT(0);
  /* Infinite loop */
  while (1)
  {
  }
}

#endif  /* USE_FULL_ASSERT */
/* Main function -------------------------------------------------------------*/
/* Flag signaling Epoch Controller has finished */

int main(void)
{
  set_vector_table_addr();
  
  HAL_Init();

  system_init_post();

  if (USE_MCU_ICACHE)
  {
    SCB_EnableICache();
  }
  else
  {
    SCB_DisableICache();
  }

  if (USE_MCU_DCACHE)
  {
    SCB_EnableDCache();
  }
  else
  {
    SCB_DisableDCache();
  }

  /* Configure the system clock */
#if VDDCORE_OVERDRIVE == 1
  upscale_vddcore_level();
  SystemClock_Config_HSI_overdrive();
#else
  SystemClock_Config_HSI_no_overdrive();
#endif
  
  /* Clear SLEEPDEEP bit of Cortex System Control Register */
  CLEAR_BIT(SCB->SCR, SCB_SCR_SLEEPDEEP_Msk);
  
  UART_Config();
  printf("BOOT\r\n");
  printf("Send TIME YYYY-MM-DD HH:MM:SS for KST sync within 10s\r\n");
  time_sync_poll(10000U);

  extern volatile int g_clock_config_status;
  if (g_clock_config_status != 0)
  {
    printf("Clock fallback active: %ld\r\n", (long)g_clock_config_status);
  }

  init_external_memories();
  printf("EXT RAM init: %d\r\n", ext_ram_status);
  printf("EXT NOR init: %d\r\n", ext_nor_status);
  RISAF_ConfigExternalRam();
  printf("RISAF ext RAM init\r\n");

  int lcd_status = -100;
  if (ext_ram_status == 0)
  {
    lcd_status = rc_display_init();
    printf("LCD init: %d\r\n", lcd_status);
    if (lcd_status == 0)
    {
      rc_display_boot("BOOT");
    }
  }
  else
  {
    printf("LCD skipped: EXT RAM failed\r\n");
  }

  if (g_clock_config_status == 0)
  {
    NPU_Config();
    RISAF_Config();
  }

  set_clk_sleep_mode();
  //uart_selftest_loop(); // Check printf redirection to UART forever
  
  cpu_clock_hz = HAL_RCC_GetCpuClockFreq();
  init_dwt();

  printf("CPU clock: %lu Hz\r\n", (unsigned long)cpu_clock_hz);
  rc_run_selfcheck();

  while (1)
  {
    time_sync_poll(time_is_set ? 50U : 1000U);
    rc_run_latency_benchmark();
    HAL_Delay(200);
  }
}


/**
  * @brief  Redirect console output to COM
  */
extern UART_HandleTypeDef UartHandle;
extern UART_HandleTypeDef UartHandle2;
extern int UartHandleReady;
extern int UartHandle2Ready;
#if defined(__ICCARM__)
__ATTRIBUTES size_t __write(int handle, const unsigned char *ch, size_t size)
{
  (void)handle;
  if (UartHandleReady) (void)HAL_UART_Transmit(&UartHandle, (uint8_t *)ch, size, 100);
  if (UartHandle2Ready) (void)HAL_UART_Transmit(&UartHandle2, (uint8_t *)ch, size, 100);
  return size;
}
#elif defined (__CC_ARM) || defined(__ARMCC_VERSION)
/* ARM Compiler 5/6 */
int fputc(int ch, FILE *f)
{
  (void)f;
  if (UartHandleReady) (void)HAL_UART_Transmit(&UartHandle, (uint8_t *)&ch, 1, 100);
  if (UartHandle2Ready) (void)HAL_UART_Transmit(&UartHandle2, (uint8_t *)&ch, 1, 100);
  return ch;
}
#else
int _write(int fd, const void *buff, int count)
{
  (void)fd;
  if (UartHandleReady) (void)HAL_UART_Transmit(&UartHandle, (uint8_t *)buff, count, 100);
  if (UartHandle2Ready) (void)HAL_UART_Transmit(&UartHandle2, (uint8_t *)buff, count, 100);
  rc_display_log_text((const char *)buff, (uint32_t)count);
  return count;
}
#endif
