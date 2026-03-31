from __future__ import annotations
import numpy as np


# Bu bölüm, FluidSynth'in ürettiği ham sesi "Cılız" veya "Patlak" çıkmasını engeller.
# Müziğin içeriğine (notalara) KARIŞMAZ, sadece sesin rengini parlatır.

def _to_stereo(y: np.ndarray):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1: return y.copy(), y.copy()
    if y.ndim == 2 and y.shape[0] == 2: return y[0].copy(), y[1].copy()
    m = y.reshape(-1)
    return m.copy(), m.copy()


def _from_stereo(L: np.ndarray, R: np.ndarray, keep_stereo: bool) -> np.ndarray:
    if keep_stereo:
        return np.stack([L.astype(np.float32), R.astype(np.float32)], axis=-1)
    return ((L + R) * 0.5).astype(np.float32)


def _dc_block(x: np.ndarray, alpha: float = 0.995) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float32)
    prev_x, prev_y = 0.0, 0.0
    for i in range(x.shape[0]):
        xi = float(x[i])
        yi = xi - prev_x + alpha * prev_y
        y[i] = yi
        prev_x, prev_y = xi, yi
    return y


def _onepole_hp(x: np.ndarray, sr: int, f_cut: float = 20.0) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float32)
    if sr <= 0: return x
    alpha = float(np.exp(-2.0 * np.pi * f_cut / max(1.0, sr)))
    prev_y, prev_x = 0.0, 0.0
    for i in range(x.shape[0]):
        xi = float(x[i])
        yi = alpha * (prev_y + xi - prev_x)
        y[i] = yi
        prev_y, prev_x = yi, xi
    return y


def _soft_clip(x: np.ndarray, drive: float = 1.1) -> np.ndarray:
    if drive != 1.0: x = x * drive
    return np.tanh(x).astype(np.float32)


def _true_peak_normalize(L: np.ndarray, R: np.ndarray, target_dbfs: float = -1.0):
    peak = max(np.max(np.abs(L)), np.max(np.abs(R))) + 1e-9
    target_lin = 10.0 ** (target_dbfs / 20.0)
    g = target_lin / peak
    return (L * g).astype(np.float32), (R * g).astype(np.float32)


def postprocess(y: np.ndarray, sr: int, keep_stereo: bool = True) -> np.ndarray:
    """
    Ses sinyalini stüdyo kalitesine yaklaştırır.
    """
    L, R = _to_stereo(y)

    # 1. Alt frekans temizliği (Gürültüyü alır)
    L, R = _dc_block(L), _dc_block(R)
    L, R = _onepole_hp(L, sr), _onepole_hp(R, sr)

    # 2. Analog sıcaklık (Soft Clip)
    L, R = _soft_clip(L, drive=1.05), _soft_clip(R, drive=1.05)

    # 3. Normalizasyon (Sesi patlatmadan yükselt)
    L, R = _true_peak_normalize(L, R, target_dbfs=-1.0)

    return _from_stereo(L, R, keep_stereo)