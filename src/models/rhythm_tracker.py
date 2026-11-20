"""
Rhythm tracker: integrates the weak cardiac component of ŷ across consecutive beats
(spec docs/superpowers/specs/2026-10-18-rhythm-tracker-design.md).

Hidden state at 100 Hz (10-ms bins): d = bins since the last beat (d = 0: a beat in this bin) and
r = length of the last RR interval in bins, RR in [RMIN, RMAX] = [33, 150] bins (40-180 bpm).
The next interval k given r has p(k | r) ∝ N(k; r, (s·r)^2) on [RMIN, RMAX]; with hazard
h(k | r) = p(k | r) / P(K >= k | r), from (d, r) the next bin is a beat with probability h(d + 1 | r), giving
state (0, d + 1), otherwise (d + 1, r). Evidence: z = per-bin maximum of the robustly standardised ŷ;
likelihood ratio of a beat exp(mu·z - mu^2/2) in states with d = 0. Scaled forward-backward gives
gamma(t) = P(d_t = 0 | segment).
"""

import numpy as np

FS = 500
BIN = 5                       # samples per 10-ms bin
RMIN, RMAX = 33, 150          # RR range in bins (0.33-1.5 s)
NR = RMAX - RMIN + 1          # number of r values (118)
ND = RMAX                     # d = 0 .. RMAX - 1
ZCLIP = 8.0
BLOCK = 5 * FS                # samples enhanced per block
CONTEXT = 10 * FS             # context on each side of a block


def robust_z(y):
    """(y - median) / (1.4826 MAD), clipped to ±ZCLIP.

    Parameters
    ----------
    y : numpy.ndarray, shape (n,)

    Returns
    -------
    numpy.ndarray, shape (n,), float64
    """
    y = np.asarray(y, dtype=np.float64)
    med = np.median(y)
    mad = np.median(np.abs(y - med))
    scale = 1.4826 * mad
    if scale < 1e-8:
        scale = y.std() + 1e-8
    return np.clip((y - med) / scale, -ZCLIP, ZCLIP)


def bin_max(z):
    """Maximum of z in consecutive bins of BIN samples (the last bin padded with -ZCLIP).

    Parameters
    ----------
    z : numpy.ndarray, shape (n,)

    Returns
    -------
    numpy.ndarray, shape (ceil(n / BIN),)
    """
    n = int(np.ceil(len(z) / BIN))
    pad = np.full(n * BIN, -ZCLIP)
    pad[:len(z)] = z
    return pad.reshape(n, BIN).max(axis=1)


def hazard(s):
    """Beat hazard per state.

    Parameters
    ----------
    s : float
        Relative RR variability (sigma = s · r).

    Returns
    -------
    numpy.ndarray, shape (ND, NR)
        Row d, column j (r = RMIN + j): probability that the interval ends at the next bin, i.e. that it
        lasts d + 1 bins. Zero for d + 1 < RMIN, one for d + 1 = RMAX.
    """
    k = np.arange(RMAX + 1, dtype=np.float64)[:, None]
    r = np.arange(RMIN, RMAX + 1, dtype=np.float64)[None, :]
    p = np.exp(-0.5 * ((k - r) / (s * r)) ** 2)
    p[:RMIN] = 0.0
    p /= p.sum(axis=0, keepdims=True)
    S = np.cumsum(p[::-1], axis=0)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        H = np.where(S > 0, p / S, 1.0)
    H[:RMIN] = 0.0
    H[RMAX] = 1.0
    return np.clip(H[1:], 0.0, 1.0)


def rr_prior_weights(rr_s, alpha, smooth_bins=3.0, floor=1e-3):
    """Per-beat weights w(r') = (pi(r') / max pi)^alpha from a population RR sample.

    pi is the histogram of the RR intervals ``rr_s`` (seconds) on the tracker's 10-ms grid [RMIN, RMAX],
    Gaussian-smoothed by ``smooth_bins`` bins and floored at ``floor`` · max. Normalising to max 1 leaves paths at
    typical heart rates unweighted (factor ~1 per beat) and penalises each beat of an atypical rhythm (e.g. half or
    double the true rate). Since w <= 1, a genuinely atypical heart rate pays a penalty on every true beat, which can
    favour a path with fewer beats. alpha = 0 gives all ones.

    Parameters
    ----------
    rr_s : array-like of float
    alpha : float
    smooth_bins : float
    floor : float

    Returns
    -------
    numpy.ndarray, shape (NR,)
    """
    from scipy.ndimage import gaussian_filter1d
    k = np.round(np.asarray(rr_s, dtype=np.float64) * FS / BIN).astype(int)
    k = k[(k >= RMIN) & (k <= RMAX)]
    h = np.bincount(k - RMIN, minlength=NR).astype(np.float64)
    h = gaussian_filter1d(h, smooth_bins, mode="nearest")
    h = np.maximum(h / max(h.max(), 1e-12), floor)
    return h ** alpha


def beat_posterior(yseg, s, mu, H=None, w=None):
    """Posterior probability of a beat in each 10-ms bin of a ŷ segment.

    Parameters
    ----------
    yseg : numpy.ndarray, shape (n,)
        ŷ at 500 Hz (any scale; standardised robustly here).
    s : float
        Relative RR variability.
    mu : float
        Assumed per-beat strength (d′) of the evidence.
    H : numpy.ndarray, optional
        ``hazard(s)``, to avoid recomputing it.
    w : numpy.ndarray, shape (NR,), optional
        Per-beat weight of the new interval r' (``rr_prior_weights``); the posterior is over paths weighted by the
        product of w over their beats. None = all ones.

    Returns
    -------
    numpy.ndarray, shape (ceil(n / BIN),)
        gamma(t) = P(beat in bin t | whole segment).
    """
    z = bin_max(robust_z(yseg))
    N = len(z)
    e = np.exp(mu * z - 0.5 * mu ** 2)
    if H is None:
        H = hazard(s)
    stay = 1.0 - H
    r = np.arange(RMIN, RMAX + 1)
    a = (np.arange(ND)[:, None] < r[None, :]) / (NR * r[None, :].astype(np.float64))
    a[0] = a[0] * e[0]
    c = np.empty(N)
    A0 = np.empty((N, NR))
    c[0] = a.sum()
    a = a / c[0]
    A0[0] = a[0]
    for t in range(1, N):
        beat = (a * H).sum(axis=1)                 # mass ending an interval of d + 1 bins
        new = np.empty_like(a)
        new[1:] = a[:-1] * stay[:-1]
        new[0] = beat[RMIN - 1:RMAX] * e[t]        # new r = d + 1 in [RMIN, RMAX]
        if w is not None:
            new[0] = new[0] * w
        c[t] = new.sum()
        a = new / c[t]
        A0[t] = a[0]
    b = np.ones((ND, NR))
    B0 = np.empty((N, NR))
    B0[-1] = b[0]
    for t in range(N - 2, -1, -1):
        nxt = np.zeros(ND)
        nxt[RMIN - 1:RMAX] = b[0] * e[t + 1] if w is None else b[0] * e[t + 1] * w
        nb = np.zeros((ND, NR))
        nb[:-1] = stay[:-1] * b[1:]
        b = (H * nxt[:, None] + nb) / c[t + 1]
        B0[t] = b[0]
    return (A0 * B0).sum(axis=1)


GATE_HALF_BINS = 3            # g(t) = P(beat within ±30 ms)


def gate(gamma, n_samples):
    """g at 500 Hz: min(1, sum of gamma within ±GATE_HALF_BINS bins), linearly interpolated from bin centres.

    Parameters
    ----------
    gamma : numpy.ndarray, shape (N,)
    n_samples : int

    Returns
    -------
    numpy.ndarray, shape (n_samples,)
    """
    full = np.convolve(gamma, np.ones(2 * GATE_HALF_BINS + 1), mode="full")
    g = np.minimum(1.0, full[GATE_HALF_BINS:GATE_HALF_BINS + len(gamma)])
    centres = np.arange(len(g)) * BIN + (BIN - 1) / 2.0
    return np.interp(np.arange(n_samples), centres, g)


def enhance(yseg, gamma, eps):
    """ŷ′ = ŷ · (eps + (1 - eps) · g); eps = 1 returns ŷ unchanged.

    Parameters
    ----------
    yseg : numpy.ndarray, shape (n,)
    gamma : numpy.ndarray, shape (ceil(n / BIN),)
    eps : float in [0, 1]

    Returns
    -------
    numpy.ndarray, shape (n,)
    """
    yseg = np.asarray(yseg, dtype=np.float64)
    if eps == 1.0:
        return yseg.copy()
    return yseg * (eps + (1.0 - eps) * gate(gamma, len(yseg)))


def enhance_block(y, b, params, length=BLOCK, H=None):
    """Enhanced y[b : b + length] computed on y[b - CONTEXT : b + length + CONTEXT] (truncated at the edges).

    Parameters
    ----------
    y : numpy.ndarray, shape (n,)
    b : int
        Block start.
    params : dict
        {"kind": "tracker", "s", "mu", "eps"[, "alpha", "rr_prior"]} or {"kind": "comb", "K"}.
        With "alpha" > 0, "rr_prior" (list of NR weights pi / max pi, see ``rr_prior_weights``) is raised to
        alpha and used as per-beat weight.
    length : int
    H : numpy.ndarray, optional
        ``hazard(params["s"])``.

    Returns
    -------
    numpy.ndarray, shape (min(b + length, n) - b,)
    """
    lo, hi = max(0, b - CONTEXT), min(len(y), b + length + CONTEXT)
    seg = np.asarray(y[lo:hi], dtype=np.float64)
    end = min(b + length, len(y))
    if params["kind"] == "tracker" and params["eps"] == 1.0:
        return seg[b - lo:end - lo].copy()
    if params["kind"] == "tracker":
        a = params.get("alpha", 0.0)
        w = np.asarray(params["rr_prior"], dtype=np.float64) ** a if a > 0 else None
        out = enhance(seg, beat_posterior(seg, params["s"], params["mu"], H, w), params["eps"])
    elif params["kind"] == "comb":
        from src.models.comb_filter import comb
        out = comb(seg, params["K"])
    else:
        raise ValueError(f"unknown kind {params['kind']!r}")
    return out[b - lo:end - lo]


def enhance_series(y, first, params):
    """Enhanced y[first:] tiled in blocks of BLOCK samples, each with its own ±CONTEXT context.

    Parameters
    ----------
    y : numpy.ndarray, shape (n,)
        Series whose index ``first`` is the first sample to return (earlier samples are context only).
    first : int
    params : dict
        As in ``enhance_block``.

    Returns
    -------
    numpy.ndarray, shape (n - first,)
    """
    H = hazard(params["s"]) if params["kind"] == "tracker" and params["eps"] != 1.0 else None
    return np.concatenate([enhance_block(y, b, params, H=H) for b in range(first, len(y), BLOCK)])


def gate_series(y, first, params):
    """Beat gate g (500 Hz, in [0, 1]) over y[first:], with the same blocks and ±CONTEXT context as enhance_series.

    For a tracker with eps = 0, enhance_series(y, first, params) == y[first:] * gate_series(y, first, params).

    Parameters
    ----------
    y : numpy.ndarray, shape (n,)
    first : int
    params : dict
        {"s", "mu"[, "alpha", "rr_prior"]} (tracker parameters; eps is not used here).

    Returns
    -------
    numpy.ndarray, shape (n - first,)
    """
    H = hazard(params["s"])
    a = params.get("alpha", 0.0)
    w = np.asarray(params["rr_prior"], dtype=np.float64) ** a if a > 0 else None
    out = []
    for b in range(first, len(y), BLOCK):
        lo, hi = max(0, b - CONTEXT), min(len(y), b + BLOCK + CONTEXT)
        seg = np.asarray(y[lo:hi], dtype=np.float64)
        end = min(b + BLOCK, len(y))
        g = gate(beat_posterior(seg, params["s"], params["mu"], H, w), len(seg))
        out.append(g[b - lo:end - lo])
    return np.concatenate(out)
