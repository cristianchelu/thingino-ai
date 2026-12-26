#include "cells.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef OJZDL_MXU2
#include "mxu2.h"
#endif

struct axis { int *s; uint8_t *a; int n; };				/* output i = (src[s] * (128 - a) + src[s + 1] * a) / 128 */
struct cells { int sw, sh, dw, dh, bits; struct axis yx, yy, cx, cy; uint8_t *tab[2]; uint8_t *row, *line[6], *mline; };

static void *al16(size_t n) { void *p; return posix_memalign(&p, 16, n) ? NULL : memset(p, 0, n); }

static void axis(struct axis *t, int src, int dst)
{
	t->n = dst, t->s = malloc(sizeof(int) * (size_t)dst), t->a = malloc((size_t)dst);
	for (int i = 0; i < dst; i++) {
		double f = (i + .5) * src / dst - .5;
		int s = (int)floor(f), a = (int)rint((f - s) * 128);

		if (s < 0)
			s = 0, a = 0;
		if (s >= src - 1)
			s = src - 2, a = 128;
		t->s[i] = s, t->a[i] = (uint8_t)a;
	}
}

/* 8 outputs at a time: int base (16 bytes), 16 selectors into 32 source bytes, 8 pairs of weights. px: bytes a sample (1 Y, 2 UV) */
static uint8_t *table(const struct axis *t, int px)
{
	int nb = t->n * px / 8;
	uint8_t *q = al16((size_t)nb * 48);

	for (int b = 0; b < nb; b++) {
		int base = t->s[b * 8 / px] * px;

		if (base + 32 > (t->s[t->n - 1] + 2) * px)		/* the last windows end with the row */
			base = (t->s[t->n - 1] + 2) * px - 32;
		memcpy(q + 48 * b, &base, sizeof(base));
		for (int j = 0; j < 8; j++) {
			int o = b * 8 + j, i = o / px, p0 = t->s[i] * px + o % px - base, p1 = p0 + px;

			q[48 * b + 16 + 2 * j] = (uint8_t)(p0 < 16 ? 2 * p0 : 2 * (p0 - 16) + 1);	/* SHUFV: 2n = byte n of the first 16 */
			q[48 * b + 17 + 2 * j] = (uint8_t)(p1 < 16 ? 2 * p1 : 2 * (p1 - 16) + 1);
			q[48 * b + 32 + 2 * j] = (uint8_t)(128 - t->a[i]), q[48 * b + 33 + 2 * j] = t->a[i];
		}
	}
	return q;
}

struct cells *cells_new(int sw, int sh, int dw, int dh, int bits)
{
	if ((bits != 7 && bits != 8) || dw % 32 || dh % 32 || sw < dw || sh < dh || sw > 3 * dw)	/* 8 outputs read a window of 32 bytes: at most 3 : 1 */
		return NULL;
	struct cells *c = calloc(1, sizeof(*c));

	c->sw = sw, c->sh = sh, c->dw = dw, c->dh = dh, c->bits = bits;
	if (sw != dw || sh != dh) {
		axis(&c->yx, sw, dw), axis(&c->yy, sh, dh), axis(&c->cx, sw / 2, dw / 2), axis(&c->cy, sh / 2, dh / 2);
		c->tab[0] = table(&c->yx, 1), c->tab[1] = table(&c->cx, 2);
	}
	c->row = al16((size_t)sw + 32), c->mline = al16((size_t)dw * 2);
	for (int i = 0; i < 6; i++)
		c->line[i] = al16((size_t)dw + 16);
	return c;
}

#ifdef OJZDL_MXU2
static const uint8_t sel[8][16] __attribute__((aligned(16))) = {
	{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 },	/* bytes a b a b */
	{ 0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29 },									/* the low byte of every half */
	{ 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 }, { 16, 18, 20, 22, 17, 19, 21, 23, 24, 26, 28, 30, 25, 27, 29, 31 },	/* words */
	{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 }, { 16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31 },	/* eights */
};

static void vert_v(const uint8_t *a, const uint8_t *b, int wb, int n, uint8_t *o)
{
	uint8_t w[16] __attribute__((aligned(16)));

	for (int i = 0; i < 16; i += 2)
		w[i] = (uint8_t)(128 - wb), w[i + 1] = (uint8_t)wb;
	{
		register const uint8_t *s __asm__("$8") = sel[0], *q __asm__("$9") = w;
		__asm__ volatile(LU1Q(16, 0, GP0) LU1Q(17, 16, GP0) LU1Q(18, 32, GP0) LU1Q(19, 0, GP1) : : "r"(s), "r"(q), "m"(w) : "memory");
	}
	int i = 0;

	for (; i + 64 <= n; i += 64) {		/* 64 bytes at a time: enough independent sums that none waits for another */
		register const uint8_t *p __asm__("$8") = a + i, *q __asm__("$9") = b + i;
		register uint8_t *d __asm__("$10") = o + i;
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 16, GP0) LU1Q(3, 16, GP1) LU1Q(8, 32, GP0) LU1Q(9, 32, GP1) LU1Q(10, 48, GP0) LU1Q(11, 48, GP1)
				 SHUFV(4, 1, 0, 16) SHUFV(5, 1, 0, 17) SHUFV(6, 3, 2, 16) SHUFV(7, 3, 2, 17)
				 SHUFV(12, 9, 8, 16) SHUFV(13, 9, 8, 17) SHUFV(14, 11, 10, 16) SHUFV(15, 11, 10, 17)
				 DOTPU(4, 4, 19, DF_H) DOTPU(5, 5, 19, DF_H) DOTPU(6, 6, 19, DF_H) DOTPU(7, 7, 19, DF_H)
				 DOTPU(12, 12, 19, DF_H) DOTPU(13, 13, 19, DF_H) DOTPU(14, 14, 19, DF_H) DOTPU(15, 15, 19, DF_H)
				 SRARI(4, 4, 7, DF_H) SRARI(5, 5, 7, DF_H) SRARI(6, 6, 7, DF_H) SRARI(7, 7, 7, DF_H)
				 SRARI(12, 12, 7, DF_H) SRARI(13, 13, 7, DF_H) SRARI(14, 14, 7, DF_H) SRARI(15, 15, 7, DF_H)
				 SHUFV(4, 5, 4, 18) SHUFV(6, 7, 6, 18) SHUFV(12, 13, 12, 18) SHUFV(14, 15, 14, 18)
				 SU1Q(4, 0, GP2) SU1Q(6, 16, GP2) SU1Q(12, 32, GP2) SU1Q(14, 48, GP2)
				 : : "r"(p), "r"(q), "r"(d) : "memory");
	}
	for (; i < n; i += 32) {
		register const uint8_t *p __asm__("$8") = a + i, *q __asm__("$9") = b + i;
		register uint8_t *d __asm__("$10") = o + i;
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 16, GP0) LU1Q(3, 16, GP1)
				 SHUFV(4, 1, 0, 16) SHUFV(5, 1, 0, 17) SHUFV(6, 3, 2, 16) SHUFV(7, 3, 2, 17)
				 DOTPU(4, 4, 19, DF_H) DOTPU(5, 5, 19, DF_H) DOTPU(6, 6, 19, DF_H) DOTPU(7, 7, 19, DF_H)
				 SRARI(4, 4, 7, DF_H) SRARI(5, 5, 7, DF_H) SRARI(6, 6, 7, DF_H) SRARI(7, 7, 7, DF_H)
				 SHUFV(4, 5, 4, 18) SHUFV(6, 7, 6, 18) SU1Q(4, 0, GP2) SU1Q(6, 16, GP2)
				 : : "r"(p), "r"(q), "r"(d) : "memory");
	}
}

static void hor_v(const uint8_t *r, const uint8_t *t, int n, uint8_t *o, int bits)
{
	{
		register const uint8_t *s __asm__("$8") = sel[2];
		__asm__ volatile(LU1Q(18, 0, GP0) : : "r"(s) : "memory");
	}
	/* 32 outputs (four windows) at a time, for the same reason */
#define HOR(S1)                                                                                                            \
	for (int i = 0; i < n; i += 32, t += 192) {                                                                        \
		register const uint8_t *p0 __asm__("$8") = r + *(const int *)(const void *)t;                              \
		register const uint8_t *p1 __asm__("$9") = r + *(const int *)(const void *)(t + 48);                       \
		register const uint8_t *p2 __asm__("$10") = r + *(const int *)(const void *)(t + 96);                      \
		register const uint8_t *p3 __asm__("$11") = r + *(const int *)(const void *)(t + 144);                     \
		register const uint8_t *k __asm__("$12") = t;                                                              \
		register uint8_t *d __asm__("$13") = o + i;                                                                \
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 0, GP1) LU1Q(3, 16, GP1)                         \
				 LU1Q(4, 0, GP2) LU1Q(5, 16, GP2) LU1Q(6, 0, GP3) LU1Q(7, 16, GP3)                         \
				 LA1Q(8, 16, GP4) LA1Q(9, 64, GP4) LA1Q(10, 112, GP4) LA1Q(11, 160, GP4)                   \
				 SHUFV(0, 1, 0, 8) SHUFV(2, 3, 2, 9) LA1Q(12, 32, GP4) SHUFV(4, 5, 4, 10) SHUFV(6, 7, 6, 11) LA1Q(13, 80, GP4) \
				 DOTPU(0, 0, 12, DF_H) DOTPU(2, 2, 13, DF_H) LA1Q(14, 128, GP4) LA1Q(15, 176, GP4)         \
				 S1(0, 0) S1(2, 2) DOTPU(4, 4, 14, DF_H) DOTPU(6, 6, 15, DF_H)                             \
				 SHUFV(0, 2, 0, 18) S1(4, 4) S1(6, 6) SU1Q(0, 0, GP5) SHUFV(4, 6, 4, 18) SU1Q(4, 16, GP5)  \
				 : : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(k), "r"(d) : "memory");                       \
	}
#define HOR_7(d, s) SRLI(d, s, 8, DF_H)
#define HOR_8(d, s) SRARI(d, s, 7, DF_H)
	if (bits == 7) {
		HOR(HOR_7)
	} else {
		HOR(HOR_8)
	}
}

static void half_v(const uint8_t *r, int n, uint8_t *o)
{
	for (int i = 0; i < n; i += 32) {
		register const uint8_t *p __asm__("$8") = r + i;
		register uint8_t *d __asm__("$9") = o + i;
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) SRLI(0, 0, 1, DF_B) SRLI(1, 1, 1, DF_B) SU1Q(0, 0, GP1) SU1Q(1, 16, GP1) : : "r"(p), "r"(d) : "memory");
	}
}

static void pack_v(uint8_t *const *l, const uint8_t *m, int w, uint8_t *o)
{
	{
		register const uint8_t *s __asm__("$8") = sel[3];
		__asm__ volatile(LU1Q(16, 0, GP0) LU1Q(17, 16, GP0) LU1Q(18, 32, GP0) LU1Q(19, 48, GP0) : : "r"(s) : "memory");
	}
	for (int x = 0; x < w; x += 16) {
		register const uint8_t *a __asm__("$8") = l[0] + x, *b __asm__("$9") = l[1] + x, *c __asm__("$10") = l[2] + x, *e __asm__("$11") = l[3] + x;
		register const uint8_t *u __asm__("$12") = l[4] + x, *v __asm__("$13") = l[5] + x, *q __asm__("$14") = m + 2 * x;
		register uint8_t *d __asm__("$15") = o + 8 * x;
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 0, GP2) LU1Q(3, 0, GP3) LU1Q(4, 0, GP4) LU1Q(5, 0, GP5) LU1Q(6, 0, GP6) LU1Q(7, 16, GP6)
				 SHUFV(8, 1, 0, 16) SHUFV(9, 3, 2, 16) SHUFV(10, 1, 0, 17) SHUFV(11, 3, 2, 17) SHUFV(12, 5, 4, 16) SHUFV(13, 5, 4, 17)
				 SHUFV(0, 9, 8, 18) SHUFV(1, 9, 8, 19) SHUFV(2, 11, 10, 18) SHUFV(3, 11, 10, 19)
				 SHUFV(4, 6, 12, 18) SHUFV(5, 6, 12, 19) SHUFV(14, 7, 13, 18) SHUFV(15, 7, 13, 19)
				 SU1Q(0, 0, GP7) SU1Q(4, 16, GP7) SU1Q(1, 32, GP7) SU1Q(5, 48, GP7) SU1Q(2, 64, GP7) SU1Q(14, 80, GP7) SU1Q(3, 96, GP7) SU1Q(15, 112, GP7)
				 : : "r"(a), "r"(b), "r"(c), "r"(e), "r"(u), "r"(v), "r"(q), "r"(d) : "memory");
	}
}
#endif

static void line(struct cells *c, const uint8_t *p, size_t st, int i, int uv, uint8_t *o, int plain)
{
	const struct axis *ax = uv ? &c->cx : &c->yx, *ay = uv ? &c->cy : &c->yy;
	int px = uv ? 2 : 1, n = c->dw;

	(void)plain;
	if (!c->tab[0]) {
		const uint8_t *r = p + (size_t)i * st;

		if (c->bits == 8) {
			memcpy(o, r, (size_t)n);
			return;
		}
#ifdef OJZDL_MXU2
		if (!plain && c->bits == 7) {
			half_v(r, n, o);
			return;
		}
#endif
		for (int x = 0; x < n; x++)
			o[x] = (uint8_t)(r[x] >> (8 - c->bits));
		return;
	}
	const uint8_t *a = p + (size_t)ay->s[i] * st, *b = a + st;
	int w = ay->a[i];
#ifdef OJZDL_MXU2
	if (!plain) {
		vert_v(a, b, w, c->sw, c->row), hor_v(c->row, c->tab[uv], n, o, c->bits);
		return;
	}
#endif
	for (int x = 0; x < c->sw; x++)
		c->row[x] = (uint8_t)((a[x] * (128 - w) + b[x] * w + 64) >> 7);
	for (int x = 0; x < n; x++) {
		const uint8_t *q = c->row + ax->s[x / px] * px + x % px;

		o[x] = (uint8_t)((q[0] * (128 - ax->a[x / px]) + q[px] * ax->a[x / px] + (c->bits == 8 ? 64 : 0)) >> (15 - c->bits));
	}
}

void cells_nv12(struct cells *c, const uint8_t *y, size_t ys, const uint8_t *uv, size_t uvs, const uint8_t *mo, uint8_t *out, int plain)
{
	int cw = c->dw / 4;

	if (!mo)
		memset(c->mline, 0, (size_t)cw * 8);
	for (int r = 0; r < c->dh / 4; r++) {
		uint8_t *o = out + (size_t)r * (size_t)cw * 32;

		for (int k = 0; k < 4; k++)
			line(c, y, ys, 4 * r + k, 0, c->line[k], plain);
		for (int k = 0; k < 2; k++)
			line(c, uv, uvs, 2 * r + k, 1, c->line[4 + k], plain);
		if (mo)
			for (int x = 0; x < cw; x++) {
				uint32_t v = mo[r * cw + x] * 0x01010101u;

				memcpy(c->mline + 8 * x, &v, 4), memcpy(c->mline + 8 * x + 4, &v, 4);
			}
#ifdef OJZDL_MXU2
		if (!plain) {
			pack_v(c->line, c->mline, c->dw, o);
			continue;
		}
#endif
		for (int x = 0; x < cw; x++, o += 32) {
			for (int k = 0; k < 4; k++)
				memcpy(o + 4 * k, c->line[k] + 4 * x, 4);
			memcpy(o + 16, c->line[4] + 4 * x, 4), memcpy(o + 20, c->line[5] + 4 * x, 4), memcpy(o + 24, c->mline + 8 * x, 8);
		}
	}
}

void cells_motion(const uint8_t *g, int gc, int gr, int dw, int dh, int bits, uint8_t *mo)
{
	uint8_t code[17], n[256], col[4 * 256];
	int cw = dw / 4;

	for (int i = 0; i < 17; i++)
		code[i] = (uint8_t)rint(i * ((1 << bits) - 1) / 16.);
	for (int x = 0; x < dw; x++)
		col[x] = (uint8_t)((2 * x + 1) * gc / (2 * dw));
	for (int r = 0; r < dh / 4; r++, mo += cw) {
		uint32_t any = 0;

		for (int k = 0; k < 4 && !any; k++) {		/* most rows have no motion: look at whole words first */
			const uint8_t *p = g + (2 * (4 * r + k) + 1) * gr / (2 * dh) * gc;
			int x = 0;

			for (uint32_t v; x + 4 <= gc; x += 4)
				memcpy(&v, p + x, 4), any |= v;
			for (; x < gc; x++)
				any |= p[x];
		}
		if (!any) {
			memset(mo, 0, (size_t)cw);
			continue;
		}
		memset(n, 0, (size_t)gc);
		for (int k = 0; k < 4; k++) {
			const uint8_t *p = g + (2 * (4 * r + k) + 1) * gr / (2 * dh) * gc;

			for (int x = 0; x < gc; x++)
				n[x] = (uint8_t)(n[x] + (p[x] != 0));
		}
		for (int x = 0; x < cw; x++)
			mo[x] = code[n[col[4 * x]] + n[col[4 * x + 1]] + n[col[4 * x + 2]] + n[col[4 * x + 3]]];
	}
}
