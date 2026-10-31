"""Weight-format decoders for the slipstream numpy reference (written from the formats' public specs).

NVFP4 (NVIDIA ModelOpt checkpoint format):
  weight        uint8 [N, K/2]   two E2M1 codes per byte, low nibble = even k
  weight_scale  float8_e4m3 [N, K/16]   one scale per 16 consecutive k
  weight_scale_2 float32 []      per-tensor scale
  W[n, k] = e2m1(code) * weight_scale[n, k // 16] * weight_scale_2

MLX affine (mlx.core.quantize, mode "affine"):
  weight uint32 [N, K*bits/32]  values packed little-endian, lowest bits first
  scales, biases bf16 [N, K/group]
  W[n, k] = q * scales[n, k // group] + biases[n, k // group]
"""
import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3_to_f32(b: np.ndarray) -> np.ndarray:
    """float8 e4m3fn (bias 7, no inf, 0x7f/0xff = NaN) -> float32."""
    b = b.astype(np.uint32)
    s = np.where(b & 0x80, -1.0, 1.0).astype(np.float32)
    e = ((b >> 3) & 0xF).astype(np.int32)
    m = (b & 0x7).astype(np.float32)
    val = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * np.exp2(e - 7.0))
    val = np.where((b & 0x7F) == 0x7F, np.nan, val)
    return (s * val).astype(np.float32)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_nvfp4(weight: np.ndarray, scale: np.ndarray, scale2: float) -> np.ndarray:
    n, kh = weight.shape
    lo = E2M1[weight & 0xF]
    hi = E2M1[weight >> 4]
    w = np.empty((n, kh * 2), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    s = e4m3_to_f32(scale)
    return w * np.repeat(s, 16, axis=1) * np.float32(scale2)


def dequant_mlx_affine(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int = 4,
                       group: int = 32) -> np.ndarray:
    n, words = weight.shape
    per = 32 // bits
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    q = ((weight[:, :, None] >> shifts) & ((1 << bits) - 1)).reshape(n, words * per).astype(np.float32)
    sc = bf16_to_f32(scales)
    bi = bf16_to_f32(biases)
    return q * np.repeat(sc, group, axis=1) + np.repeat(bi, group, axis=1)


def dequant_mxfp8(weight_e4m3: np.ndarray, scale_e8m0: np.ndarray, block: int = 32) -> np.ndarray:
    """OCP MX FP8: E4M3 elements, one E8M0 (power-of-two, bias 127) scale per `block` consecutive k."""
    w = e4m3_to_f32(weight_e4m3)
    s = np.exp2(scale_e8m0.astype(np.float32) - 127.0)
    return w * np.repeat(s, block, axis=1)
