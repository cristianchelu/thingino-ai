/* cells: the net's input straight from NV12: a picture in 4x4 cells of 32 codes (cells.py): 16 Y, 2 x (U V U V), 8 x the cell's motion share. bits 8 or 7 (0..127) */
#ifndef CELLS_H
#define CELLS_H
#include <stddef.h>
#include <stdint.h>
struct cells;
struct cells *cells_new(int sw, int sh, int dw, int dh, int bits);	/* bilinear from sw x sh; the same size: no resampling */
/* mo: (dw / 4) x (dh / 4) codes or NULL (0); out: dh / 4 x dw / 4 x 32, 16-byte aligned. plain: the C loops, for tests */
void cells_nv12(struct cells *c, const uint8_t *y, size_t ys, const uint8_t *uv, size_t uvs, const uint8_t *mo, uint8_t *out, int plain);
/* the ISP's grid gc x gr (0 = still) -> a code per cell: the share of the cell's 16 pixels whose block moved */
void cells_motion(const uint8_t *g, int gc, int gr, int dw, int dh, int bits, uint8_t *mo);
#endif
