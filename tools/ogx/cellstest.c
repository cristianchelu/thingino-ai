#include "cells.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
int main(int argc, char **v)
{
	static const int k[][4] = { { 640, 360, 384, 224 }, { 384, 224, 384, 224 }, { 640, 360, 320, 192 }, { 224, 128, 224, 128 }, { 640, 360, 224, 128 } };
	uint32_t s = 7;
	for (size_t q = 0; q < 2 * sizeof(k) / sizeof(*k); q++) {
		int bits = 7 + (int)(q % 2), sw = k[q / 2][0], sh = k[q / 2][1], dw = k[q / 2][2], dh = k[q / 2][3], N = argc > 1 ? atoi(v[1]) : 3;
		size_t n = (size_t)(sw * sh * 3 / 2), m = (size_t)(dw * dh * 2);
		uint8_t *p, *a, *b, *g = malloc(81 * 72), *mo = malloc((size_t)(dw * dh / 16));
		double *t = malloc(sizeof(double) * (size_t)N), *u = malloc(sizeof(double) * (size_t)N);
		if (posix_memalign((void **)&p, 16, n + 64) || posix_memalign((void **)&a, 16, m) || posix_memalign((void **)&b, 16, m)) return 1;
		for (size_t i = 0; i < n; i++) s = s * 1664525u + 1013904223u, p[i] = (uint8_t)(s >> 24);
		for (int i = 0; i < 81 * 72; i++) s = s * 1664525u + 1013904223u, g[i] = s >> 28 == 0;
		struct cells *c = cells_new(sw, sh, dw, dh, bits);
		for (int i = 0; i < N; i++) {
			double t0 = now(); cells_motion(g, 72, 81, dw, dh, bits, mo);
			double t1 = now(); cells_nv12(c, p, (size_t)sw, p + sw * sh, (size_t)sw, mo, a, 0);
			t[i] = now() - t1, u[i] = t1 - t0;
		}
		cells_nv12(c, p, (size_t)sw, p + sw * sh, (size_t)sw, mo, b, 1);
		qsort(t, (size_t)N, sizeof(double), cmp), qsort(u, (size_t)N, sizeof(double), cmp);
		printf("%d bits, %dx%d -> %dx%d: %s, picture %.2f ms, motion %.2f ms (medians of %d)\n", bits, sw, sh, dw, dh, memcmp(a, b, m) ? "DIFFERS from the plain loops" : "same as the plain loops", t[N / 2], u[N / 2], N);
	}
	return 0;
}
