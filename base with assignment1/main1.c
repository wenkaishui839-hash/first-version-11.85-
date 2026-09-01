#include <stdio.h>
#include <stdlib.h>
#define _USE_MATH_DEFINES
#include <math.h>

extern void execute_rdfft_rvv_f32(float* Y, const float* W_re, const float* W_im, int N);
extern void generate_rdfft_twiddle_factors(float* W_re, float* W_im, int N);

int main() {
    /* 关闭 stdout 缓冲，确保 START/END 标记即时输出到管道 */
    setvbuf(stdout, NULL, _IONBF, 0);

    /* === 可调参数 === */
    const int N      = 256;   /* FFT 点数 (2的幂) */
    const int WARMUP = 10;    /* 预热次数 */
    const int REPS   = 100;   /* 正式跑分次数 */

    float* Y    = (float*)malloc(N * sizeof(float));
    float* W_re = (float*)malloc((N / 2) * sizeof(float));
    float* W_im = (float*)malloc((N / 2) * sizeof(float));

    /* 构造测试信号 */
    for (int n = 0; n < N; n++) {
        Y[n] = (float)sin(2.0 * M_PI * n / N)
             + 0.5f * (float)sin(4.0 * M_PI * n / N);
    }

    /* 预生成旋转因子 (不计时) */
    generate_rdfft_twiddle_factors(W_re, W_im, N);

    /* 预热 */
    for (int r = 0; r < WARMUP; r++) {
        execute_rdfft_rvv_f32(Y, W_re, W_im, N);
    }

    /* ---- 从这里开始用 Spike -l 统计指令 ---- */
    printf("START\n");
    for (int r = 0; r < REPS; r++) {
        execute_rdfft_rvv_f32(Y, W_re, W_im, N);
    }
    printf("END\n");
    /* ---- 统计到这里结束 ---- */

    /* 抽样检查输出前几个频点 (确认结果正确) */
    printf("Check: Y[0]=%.4f Y[1]=%.4f Y[%d]=%.4f\n",
           (double)Y[0], (double)Y[1], N/2, (double)Y[N/2]);

    free(Y); free(W_re); free(W_im);
    return 0;
}
