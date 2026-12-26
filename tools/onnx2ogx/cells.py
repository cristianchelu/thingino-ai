"""cells.py IN.onnx OUT.onnx [BITS=8]: the same net with its first 4x4 / stride 4 layer as a 1x1 layer on 4x4 cells straight from NV12:
32 codes per cell: 16 Y (row major), 2 x (U V U V), 8 x the motion share of the cell (0 still .. the highest code all of it moved). No colour conversion.
8 bits: exact but for the motion, which is averaged over the cell; the first layer runs with 32-bit sums. 7 bits (convert.py --input7): the T31's int16
path takes the layer, a little faster, but it squeezes the weights of this layer:
the outputs end up slightly further from the float net's (measured on 60 pictures).
pack() makes the input from RGB + a motion plane, for calibration and tests."""
import sys
import numpy as np

YUV = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def pack(rgb, mo=None, bits=8):
    """uint8 [H, W, 3] + plane [H, W] 128 / 255 -> uint8 [H/4, W/4, 32]"""
    H, W, _ = rgb.shape
    p = rgb.astype(np.float64) @ YUV.T
    y = np.clip(np.rint(p[..., 0]), 0, 255).astype(np.uint8)
    uv = np.clip(np.rint(p[..., 1:].reshape(H // 2, 2, W // 2, 2, 2).mean((1, 3)) + 128), 0, 255).astype(np.uint8)
    return pack_nv12(y, uv, mo, bits)


def pack_nv12(y, uv, mo=None, bits=8):
    H, W = y.shape
    o = np.zeros((H // 4, W // 4, 32), np.uint8)
    o[..., :16] = y.reshape(H // 4, 4, W // 4, 4).transpose(0, 2, 1, 3).reshape(H // 4, W // 4, 16) >> 8 - bits
    o[..., 16:24] = uv.reshape(H // 4, 2, W // 4, 2, 2).transpose(0, 2, 1, 3, 4).reshape(H // 4, W // 4, 8) >> 8 - bits
    if mo is not None:
        f = (mo > 200).reshape(H // 4, 4, W // 4, 4).mean((1, 3))
        o[..., 24:] = np.rint(f * ((1 << bits) - 1)).astype(np.uint8)[..., None]
    return o


def main(a, b, bits=8):
    k = 1 << 8 - int(bits)                                                         # a code c stands for k c + (k - 1) / 2
    import onnx
    from onnx import numpy_helper as nh
    m = onnx.load(a)
    g = m.graph
    q = next(n for n in g.node if n.op_type == "Conv")
    I = {i.name: i for i in g.initializer}
    w, bi = nh.to_array(I[q.input[1]]).astype(np.float64), nh.to_array(I[q.input[2]]).astype(np.float64)
    oc, ic, kh, kw = w.shape
    assert q.input[0] == g.input[0].name and (kh, kw) == (4, 4) and ic in (3, 4)
    p = np.einsum("ocyx,cr->oryx", w[:, :3], np.linalg.inv(YUV))                   # on Y/255, (U - 128)/255, (V - 128)/255
    bi = bi - 128 / 255 * p[:, 1:].sum((1, 2, 3)) + (k - 1) / 2 / 255 * p.sum((1, 2, 3))
    n = np.zeros((oc, 32))
    n[:, :16] = k * p[:, 0].reshape(oc, 16)
    c = p[:, 1:].reshape(oc, 2, 2, 2, 2, 2).sum((3, 5))                            # o, uv, row, col
    n[:, 16:24] = k * c.transpose(0, 2, 3, 1).reshape(oc, 8)
    if ic == 4:
        s = w[:, 3].sum((1, 2))
        n[:, 24:] = s[:, None] / 8 * (1 if k == 2 else 127 / 255)                  # the plane goes from 128 to 255
        bi = bi + 128 / 255 * s
    I[q.input[1]].CopyFrom(nh.from_array(n[..., None, None].astype(np.float32), q.input[1]))
    I[q.input[2]].CopyFrom(nh.from_array(bi.astype(np.float32), q.input[2]))
    for t in q.attribute:
        if t.name == "kernel_shape":
            t.ints[:] = [1, 1]
        elif t.name == "strides":
            t.ints[:] = [1, 1]
    d = g.input[0].type.tensor_type.shape.dim
    d[1].dim_value, d[2].dim_value, d[3].dim_value = 32, d[2].dim_value // 4, d[3].dim_value // 4
    del g.value_info[:]
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, b)


if __name__ == "__main__":
    main(*sys.argv[1:])
