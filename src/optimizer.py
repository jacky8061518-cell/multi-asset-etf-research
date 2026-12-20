"""組合配置：共變異數估計、各種配置方法、Black-Litterman。"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TD = 252

METHODS = {
    "equal": "等權重",
    "min_var": "最小變異數",
    "max_sharpe": "最大 Sharpe（報酬收縮）",
    "risk_parity": "風險平價",
    "black_litterman": "Black-Litterman（加入觀點）",
}


@dataclass(frozen=True)
class Constraints:
    lb: float = 0.02            # 單一標的下限
    ub: float = 0.30            # 單一標的上限（參考台灣組合型基金單一子基金 ≤30%）
    groups: tuple = ()          # ((資產類別, 下限, 上限), ...)


@dataclass(frozen=True)
class BLViews:
    views: tuple = ()           # ((代碼, 預期年化報酬, 信心 0–1), ...)
    delta: float = 2.5          # 風險趨避係數
    tau: float = 0.05


# ───────────────────────── 估計 ─────────────────────────
def ledoit_wolf_corr(R: np.ndarray) -> np.ndarray:
    """對標準化報酬做 Ledoit-Wolf（目標為單位矩陣），即把相關係數往 0 收縮。"""
    X = (R - R.mean(0)) / R.std(0)
    T, N = X.shape
    S = X.T @ X / T
    m = np.trace(S) / N
    F = m * np.eye(N)
    d2 = np.sum((S - F) ** 2) / N
    b_bar2 = (np.sum(np.sum(X ** 2, axis=1) ** 2) - T * np.sum(S ** 2)) / (T ** 2 * N)
    shrink = min(b_bar2, d2) / d2 if d2 > 0 else 1.0
    C = shrink * F + (1 - shrink) * S
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def estimate(rets: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """年化預期報酬（樣本平均）與收縮後共變異數。"""
    R = rets.values
    vol = R.std(0) * np.sqrt(TD)
    cov = ledoit_wolf_corr(R) * np.outer(vol, vol)
    mu = pd.Series(R.mean(0) * TD, index=rets.columns)
    return mu, pd.DataFrame(cov, index=rets.columns, columns=rets.columns)


def risk_contrib(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """各標的對組合波動的貢獻比例（加總 = 1）。"""
    port_var = w @ cov @ w
    return w * (cov @ w) / port_var


# ───────────────────────── Black-Litterman ─────────────────────────
def black_litterman(cov: pd.DataFrame, bl: BLViews, w_mkt: np.ndarray) -> pd.Series:
    """先驗為均衡隱含報酬；觀點為絕對觀點，信心用 Idzorek 近似換成 Ω。"""
    S = cov.values
    pi = bl.delta * S @ w_mkt
    views = [v for v in bl.views if v[0] in cov.index]
    if not views:
        return pd.Series(pi, index=cov.index)
    idx = {t: i for i, t in enumerate(cov.index)}
    P = np.zeros((len(views), len(idx)))
    Q = np.zeros(len(views))
    omega = np.zeros(len(views))
    for k, (t, q, conf) in enumerate(views):
        P[k, idx[t]] = 1
        Q[k] = q
        conf = float(np.clip(conf, 0.01, 0.99))
        omega[k] = (1 - conf) / conf * bl.tau * (P[k] @ S @ P[k])
    tS_inv = np.linalg.inv(bl.tau * S)
    O_inv = np.diag(1 / omega)
    post = np.linalg.solve(tS_inv + P.T @ O_inv @ P, tS_inv @ pi + P.T @ O_inv @ Q)
    return pd.Series(post, index=cov.index)


# ───────────────────────── 最佳化 ─────────────────────────
def _constraints(tickers, classes: dict[str, str], cons: Constraints):
    out = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for g, lo, hi in cons.groups:
        mask = np.array([classes.get(t) == g for t in tickers], dtype=float)
        if not mask.any():
            continue
        out.append({"type": "ineq", "fun": lambda w, m=mask, lo=lo: m @ w - lo})
        out.append({"type": "ineq", "fun": lambda w, m=mask, hi=hi: hi - m @ w})
    return out


def check_feasible(n: int, cons: Constraints) -> str | None:
    if n * cons.lb > 1 + 1e-9:
        return f"{n} 檔 × 下限 {cons.lb:.0%} 超過 100%，請降低下限或減少標的。"
    if n * cons.ub < 1 - 1e-9:
        return f"{n} 檔 × 上限 {cons.ub:.0%} 不到 100%，請提高上限或增加標的。"
    return None


def optimize(
    rets: pd.DataFrame,
    method: str,
    classes: dict[str, str],
    cons: Constraints,
    rf: float = 0.0,
    bl: BLViews | None = None,
) -> tuple[pd.Series, dict]:
    """回傳 (權重, 附加資訊)。附加資訊含預期報酬向量、共變異數、是否收斂。"""
    tickers = list(rets.columns)
    n = len(tickers)
    mu, cov = estimate(rets)
    S = cov.values
    info = {"mu": mu, "cov": cov, "ok": True, "msg": ""}

    if method == "equal":
        w = np.full(n, 1 / n)
        info["msg"] = "等權重不套用限制條件。"
        return pd.Series(w, index=tickers), info

    bounds = [(cons.lb, cons.ub)] * n
    cs = _constraints(tickers, classes, cons)
    x0 = np.full(n, 1 / n)

    if method == "min_var":
        obj = lambda w: w @ S @ w
    elif method == "max_sharpe":
        # 歷史平均報酬雜訊大：往橫斷面平均收縮一半
        m = 0.5 * mu.values + 0.5 * mu.values.mean()
        info["mu"] = pd.Series(m, index=tickers)
        obj = lambda w: -(w @ m - rf) / np.sqrt(w @ S @ w)
    elif method == "risk_parity":
        # 以反波動權重為起點，目標函數用百分比尺度，SLSQP 較容易收斂
        iv = 1 / np.sqrt(np.diag(S))
        x0 = np.clip(iv / iv.sum(), cons.lb, cons.ub)
        x0 /= x0.sum()
        obj = lambda w: np.sum((risk_contrib(w, S) * 100 - 100 / n) ** 2)
    elif method == "black_litterman":
        bl = bl or BLViews()
        post = black_litterman(cov, bl, x0)
        info["mu"] = post + rf
        obj = lambda w: -(w @ post.values - bl.delta / 2 * w @ S @ w)
    else:
        raise ValueError(method)

    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cs,
                   options={"maxiter": 2000, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    # SLSQP 在解落在邊界時常回報 linesearch 失敗，但解本身可行；以實際是否滿足限制判斷
    tol = 1e-4
    feasible = (w >= cons.lb - tol).all() and (w <= cons.ub + tol).all() and all(
        c["fun"](w) >= -tol for c in cs if c["type"] == "ineq")
    info["ok"] = bool(res.success or feasible)
    at_bound = [t for t, x in zip(tickers, w) if x >= cons.ub - tol or x <= cons.lb + tol]
    if not info["ok"]:
        info["msg"] = f"最佳化未收斂（{res.message}），限制條件可能互相衝突。"
    elif method == "risk_parity" and at_bound:
        info["msg"] = (f"{', '.join(at_bound)} 觸及單一標的上下限，"
                       "風險貢獻無法完全均等，已取限制內最接近的解。")
    return pd.Series(w, index=tickers), info


def portfolio_stats(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float) -> dict:
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov.values @ w))
    return {"預期報酬": ret, "預期波動": vol, "預期 Sharpe": (ret - rf) / vol if vol else np.nan}
