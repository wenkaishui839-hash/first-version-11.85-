/* ========================================================================
 * infer_main.c — 任务四第二步: NICE 前向推理 入口
 *
 * 用法:
 *   ./nice_infer [circulant_weights.txt] [scaling_weights.txt] [z_input.txt]
 * 三个参数依次为: 循环层权重 / 缩放层权重 / 输入噪声。
 * 结果写到 stdout, 由 Makefile 重定向到 x_out.txt / x_out_rvv.txt。
 * 缺省为当前目录下的同名文件。
 * ======================================================================== */
#include <stdio.h>
#include <stdlib.h>

#include "load_weights.h"
#include "circulant_op.h"
#include "inference.h"

static int read_float_file(const char *path, float *dst, int n) {
  FILE *fp = fopen(path, "r");
  if (!fp) {
    fprintf(stderr, "[infer] 无法打开输入文件: %s\n", path);
    return -1;
  }
  for (int i = 0; i < n; i++) {
    if (fscanf(fp, "%f", &dst[i]) != 1) {
      fprintf(stderr, "[infer] 读取 %s 第 %d 个数失败\n", path, i);
      fclose(fp);
      return -1;
    }
  }
  fclose(fp);
  return 0;
}

/* 结果写到 stdout: pk(proxy kernel) 下无法 fopen("w") 创建文件, 且 pk 会把
 * stdout/stderr 都经 HTIF 合并进 spike 的 stdout; 因此这里只往 stdout 写纯数值,
 * 由 Makefile 用 shell 重定向落盘 (x_out.txt / x_out_rvv.txt)。 */
static void emit_float_output(const float *src, int n) {
  for (int i = 0; i < n; i++) {
    printf("%.9g", src[i]);
    if (i + 1 < n) printf(" ");
  }
  printf("\n");
  fflush(stdout);
}

int main(int argc, char **argv) {
  const char *circ_path  = argc > 1 ? argv[1] : "circulant_weights.txt";
  const char *scale_path = argc > 2 ? argv[2] : "scaling_weights.txt";
  const char *z_path     = argc > 3 ? argv[3] : "z_input.txt";

  NICEModel model;
  if (load_circulant_weights(circ_path, &model) != 0) return 1;
  if (load_scaling_weights(scale_path, &model.scaling) != 0) {
    free_nice_model(&model);
    return 1;
  }

  /* 结构校验: 与 padded-block-circ 模型一致 */
  if (model.n_layers != 24 ||
      model.scaling.num_features != NICE_PADDED ||
      model.layers[0].block_size != NICE_BLOCK) {
    fprintf(stderr, "[infer] 模型结构与预期不符: layers=%d num_features=%d block=%d\n",
            model.n_layers, model.scaling.num_features, model.layers[0].block_size);
    free_nice_model(&model);
    return 1;
  }

  float *z     = (float *)malloc(NICE_PADDED * sizeof(float));
  float *x_out = (float *)malloc(NICE_ORIGINAL * sizeof(float));
  float *work  = (float *)malloc(NICE_WORK_FLOATS * sizeof(float));
  if (!z || !x_out || !work) {
    fprintf(stderr, "[infer] 内存分配失败\n");
    return 1;
  }

  if (read_float_file(z_path, z, NICE_PADDED) != 0) return 1;

  circulant_op_init(NICE_BLOCK);
  nice_sample(&model, z, x_out, work);

  emit_float_output(x_out, NICE_ORIGINAL);

  free(z);
  free(x_out);
  free(work);
  free_nice_model(&model);
  return 0;
}
