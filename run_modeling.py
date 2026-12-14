import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

OUT_DIR = r"C:\Users\Эдуард\.gemini\antigravity\scratch\torgashov_coursework"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Consistent academic plot styling
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#4a5c6e"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.color"] = "#2c3e50"
plt.rcParams["ytick.color"] = "#2c3e50"

SLATE = "#4a5c6e"
NAVY = "#1f3a52"
STEEL = "#3b7ea1"
CORAL = "#c0392b"
TEAL = "#2e8b57"
AMBER = "#d48806"
LIGHT_GRAY = "#e5e9f0"


def generate_synthetic_market_data(n_days=756, seed=42):
    """
    Generate realistic synthetic daily market data (3 trading years, 252 days/yr)
    for market index MKT and three stocks (Asset A, Asset B, Asset C)
    combining CAPM factor structure with GARCH(1,1) volatility clustering.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    rf_annual = 0.10
    rf_daily = rf_annual / 252.0

    # Market factor MKT with GARCH(1,1) volatility
    omega_m, alpha_m, beta_m = 0.000008, 0.09, 0.87
    mu_m_annual = 0.30
    mu_m_daily = mu_m_annual / 252.0

    sigma2_m = np.zeros(n_days)
    r_m = np.zeros(n_days)
    sigma2_m[0] = omega_m / (1.0 - alpha_m - beta_m)
    z_m = rng.standard_t(df=7, size=n_days)
    z_m = z_m / np.sqrt(7.0 / 5.0)  # unit variance

    for t in range(n_days):
        if t > 0:
            eps_prev = r_m[t - 1] - mu_m_daily
            sigma2_m[t] = omega_m + alpha_m * (eps_prev ** 2) + beta_m * sigma2_m[t - 1]
        r_m[t] = mu_m_daily + np.sqrt(sigma2_m[t]) * z_m[t]

    # Asset parameters: (name, S0, alpha_annual, beta_true, omega_idio, alpha_g, beta_g, df_t)
    asset_specs = {
        "Asset_A": {"label": "Актив А (защитный)", "S0": 280.0, "alpha_a": 0.018, "beta": 0.72,
                    "omega": 0.000006, "a_g": 0.06, "b_g": 0.88, "df": 10},
        "Asset_B": {"label": "Актив Б (циклический)", "S0": 150.0, "alpha_a": 0.032, "beta": 1.32,
                    "omega": 0.000012, "a_g": 0.11, "b_g": 0.84, "df": 6},
        "Asset_C": {"label": "Актив В (сырьевой)", "S0": 420.0, "alpha_a": -0.008, "beta": 0.98,
                    "omega": 0.000009, "a_g": 0.08, "b_g": 0.86, "df": 8},
    }

    dates = pd.bdate_range(start="2023-01-09", periods=n_days + 1)
    returns = {"MKT": r_m}
    prices = {"MKT": np.zeros(n_days + 1)}
    prices["MKT"][0] = 3000.0
    for t in range(n_days):
        prices["MKT"][t + 1] = prices["MKT"][t] * np.exp(r_m[t])

    for key, sp in asset_specs.items():
        idio_var = np.zeros(n_days)
        idio_r = np.zeros(n_days)
        idio_var[0] = sp["omega"] / (1.0 - sp["a_g"] - sp["b_g"])
        z = rng.standard_t(df=sp["df"], size=n_days)
        z = z / np.sqrt(sp["df"] / (sp["df"] - 2.0))
        for t in range(n_days):
            if t > 0:
                idio_var[t] = sp["omega"] + sp["a_g"] * (idio_r[t - 1] ** 2) + sp["b_g"] * idio_var[t - 1]
            idio_r[t] = np.sqrt(idio_var[t]) * z[t]

        r_i = rf_daily + sp["alpha_a"] / 252.0 + sp["beta"] * (r_m - rf_daily) + idio_r
        returns[key] = r_i
        p = np.zeros(n_days + 1)
        p[0] = sp["S0"]
        for t in range(n_days):
            p[t + 1] = p[t] * np.exp(r_i[t])
        prices[key] = p

    df_prices = pd.DataFrame(prices, index=dates)
    df_returns = pd.DataFrame(returns, index=dates[1:])
    return df_prices, df_returns, rf_annual, asset_specs


def fit_garch11(r):
    """Estimate GARCH(1,1) parameters via Gaussian Quasi-MLE."""
    mean_r = np.mean(r)
    eps = r - mean_r
    var0 = np.var(eps)

    def neg_loglik(params):
        omega, alpha, beta = params
        if omega <= 1e-10 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.999:
            return 1e10
        n = len(eps)
        sigma2 = np.zeros(n)
        sigma2[0] = var0
        for t in range(1, n):
            sigma2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sigma2[t - 1]
            if sigma2[t] <= 1e-12:
                return 1e10
        ll = 0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sigma2) + (eps ** 2) / sigma2)
        return ll

    x0 = [var0 * 0.05, 0.08, 0.87]
    bounds = [(1e-9, var0), (1e-4, 0.45), (0.3, 0.98)]
    res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds)
    omega, alpha, beta = res.x
    sigma2 = np.zeros(len(eps))
    sigma2[0] = var0
    for t in range(1, len(eps)):
        sigma2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sigma2[t - 1]
    sigma = np.sqrt(sigma2)
    return {
        "mu_daily": float(mean_r),
        "omega": float(omega),
        "alpha": float(alpha),
        "beta": float(beta),
        "persistence": float(alpha + beta),
        "uncond_vol_annual": float(np.sqrt((omega / (1.0 - alpha - beta)) * 252.0)),
        "loglik": float(-res.fun),
        "sigma_daily": sigma,
    }


def black_scholes(S, K, T, r, sigma, option_type="call"):
    """Analytical Black-Scholes-Merton price and Greeks."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        price = S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
        delta = stats.norm.cdf(d1)
        theta = (-(S * stats.norm.pdf(d1) * sigma) / (2.0 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * stats.norm.cdf(d2))
    else:
        price = K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)
        delta = stats.norm.cdf(d1) - 1.0
        theta = (-(S * stats.norm.pdf(d1) * sigma) / (2.0 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * stats.norm.cdf(-d2))
    gamma = stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * stats.norm.pdf(d1) * np.sqrt(T)
    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta_annual": float(theta),
        "theta_daily": float(theta / 252.0),
    }


def binomial_crr(S, K, T, r, sigma, N=200, option_type="call"):
    """Cox-Ross-Rubinstein binomial tree for European options."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    j = np.arange(N + 1)
    ST = S * (u ** j) * (d ** (N - j))
    if option_type == "call":
        V = np.maximum(ST - K, 0.0)
    else:
        V = np.maximum(K - ST, 0.0)

    for _ in range(N):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
    return float(V[0])


def monte_carlo_bs(S, K, T, r, sigma, M=100000, option_type="call", antithetic=True, seed=123):
    """Monte Carlo European option pricing under risk-neutral GBM."""
    rng = np.random.default_rng(seed)
    if antithetic:
        half = M // 2
        Z_pos = rng.standard_normal(half)
        Z = np.concatenate([Z_pos, -Z_pos])
    else:
        Z = rng.standard_normal(M)
    ST = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    if option_type == "call":
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)
    disc_payoffs = np.exp(-r * T) * payoffs
    if antithetic:
        pair_payoffs = 0.5 * (disc_payoffs[:half] + disc_payoffs[half:])
        price = float(np.mean(pair_payoffs))
        std_err = float(np.std(pair_payoffs, ddof=1) / np.sqrt(half))
    else:
        price = float(np.mean(disc_payoffs))
        std_err = float(np.std(disc_payoffs, ddof=1) / np.sqrt(len(disc_payoffs)))
    return price, std_err, ST


def draw_box(ax, x, y, w, h, text, facecolor="#f4f6f9", edgecolor=NAVY, fontsize=9.5, fontweight="bold"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=1.3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color="#1a252f", linespacing=1.25)


def make_fig1_conceptual_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(5.0, 5.3, "Система математических моделей ценообразования на рынке ценных бумаг",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)

    draw_box(ax, 2.5, 4.15, 5.0, 0.72, "Теория ценообразования активов\n(принцип отсутствия арбитража, риск-нейтральность)",
             facecolor="#e8eef5", edgecolor=NAVY, fontsize=9.2)

    draw_box(ax, 0.3, 2.55, 2.8, 0.95, "Равновесные и факторные\nмодели доходности\n(Марковиц, CAPM, APT)",
             facecolor="#f7f9fc", edgecolor=STEEL, fontsize=9.0)
    draw_box(ax, 3.6, 2.55, 2.8, 0.95, "Стохастические модели\nдинамики цен и опционов\n(GBM, Ито, Блэк-Шоулз)",
             facecolor="#f7f9fc", edgecolor=STEEL, fontsize=9.0)
    draw_box(ax, 6.9, 2.55, 2.8, 0.95, "Эконометрические модели\nусловной волатильности\n(ARCH, GARCH(1,1))",
             facecolor="#f7f9fc", edgecolor=STEEL, fontsize=9.0)

    draw_box(ax, 0.3, 0.75, 2.8, 1.05, "Оценка требуемой доходности\nи систематического риска β;\nстоимость капитала",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5, fontweight="normal")
    draw_box(ax, 3.6, 0.75, 2.8, 1.05, "Численные методы оценки:\nбиномиальное дерево CRR,\nметод Монте-Карло, греки",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5, fontweight="normal")
    draw_box(ax, 6.9, 0.75, 2.8, 1.05, "Прогноз волатильности σ_t,\nрасчёт метрик риска\nVaR / CVaR и бэктестинг",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5, fontweight="normal")

    arrow_kw = dict(arrowstyle="-|>", color=NAVY, lw=1.2, mutation_scale=12)
    ax.annotate("", xy=(1.7, 3.55), xytext=(4.2, 4.12), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 3.55), xytext=(5.0, 4.12), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 3.55), xytext=(5.8, 4.12), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.7, 1.85), xytext=(1.7, 2.52), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 1.85), xytext=(5.0, 2.52), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 1.85), xytext=(8.3, 2.52), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.45, 3.02), xytext=(6.85, 3.02),
                arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.2, ls="--", mutation_scale=11))
    ax.text(6.65, 3.22, "$\\sigma_t$", ha="center", va="bottom", fontsize=9.5, color=CORAL, fontweight="bold")

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG_DIR, "fig1.png"), dpi=300)
    plt.close()


def make_fig2_prices_returns(df_prices, df_returns):
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.0), dpi=300, sharex=True)
    norm = df_prices / df_prices.iloc[0] * 100.0
    axes[0].plot(norm.index, norm["MKT"], label="Рыночный индекс (MKT)", color=NAVY, lw=1.6)
    axes[0].plot(norm.index, norm["Asset_A"], label="Актив А (защитный)", color=TEAL, lw=1.2)
    axes[0].plot(norm.index, norm["Asset_B"], label="Актив Б (циклический)", color=CORAL, lw=1.2)
    axes[0].plot(norm.index, norm["Asset_C"], label="Актив В (сырьевой)", color=STEEL, lw=1.2)
    axes[0].set_ylabel("Нормированная цена (база = 100)", fontsize=9.5)
    axes[0].set_title("Динамика нормированных цен закрытия и дневных логарифмических доходностей", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    axes[0].grid(True, alpha=0.3, linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(df_returns.index, df_returns["Asset_B"] * 100.0, color=SLATE, lw=0.75, label="Лог-доходность Актива Б, %")
    axes[1].axhline(0, color=CORAL, lw=0.8, ls="--")
    axes[1].set_ylabel("Дневная доходность, %", fontsize=9.5)
    axes[1].set_xlabel("Торговая дата", fontsize=9.5)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    axes[1].grid(True, alpha=0.3, linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2.png"), dpi=300)
    plt.close()


def make_fig3_return_distribution(r_b):
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    r_pct = r_b * 100.0
    ax.hist(r_pct, bins=38, density=True, color=SLATE, alpha=0.72, edgecolor="white", label="Эмпирическое распределение (Актив Б)")
    x = np.linspace(r_pct.min() - 1, r_pct.max() + 1, 400)
    mu, sd = np.mean(r_pct), np.std(r_pct, ddof=1)
    ax.plot(x, stats.norm.pdf(x, mu, sd), color=CORAL, lw=2.0, label=f"Нормальное распределение N({mu:.2f}%, {sd:.2f}%)")
    kde = stats.gaussian_kde(r_pct)
    ax.plot(x, kde(x), color=NAVY, lw=1.6, ls="--", label="Ядерная оценка плотности (KDE)")

    ax.set_title("Распределение дневных логарифмических доходностей Актива Б", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_xlabel("Дневная логарифмическая доходность, %", fontsize=9.5)
    ax.set_ylabel("Плотность вероятности", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.8)
    ax.grid(True, alpha=0.3, ls="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3.png"), dpi=300)
    plt.close()


def make_fig4_capm(df_returns, rf_annual, capm_results):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=300)
    rf_daily = rf_annual / 252.0
    ex_m = (df_returns["MKT"] - rf_daily) * 100.0
    x_line = np.linspace(ex_m.min(), ex_m.max(), 100)

    colors = {"Asset_A": TEAL, "Asset_B": CORAL, "Asset_C": STEEL}
    names = {"Asset_A": "Актив А", "Asset_B": "Актив Б", "Asset_C": "Актив В"}

    for k in ["Asset_A", "Asset_B", "Asset_C"]:
        ex_i = (df_returns[k] - rf_daily) * 100.0
        res = capm_results[k]
        axes[0].scatter(ex_m, ex_i, alpha=0.18, s=12, color=colors[k])
        y_line = res["alpha_daily"] * 100.0 + res["beta"] * x_line
        axes[0].plot(x_line, y_line, color=colors[k], lw=2.0,
                     label=f"{names[k]} (β = {res['beta']:.2f}, R² = {res['r2']:.2f})")

    axes[0].axhline(0, color="#888", lw=0.7)
    axes[0].axvline(0, color="#888", lw=0.7)
    axes[0].set_title("Характеристические линии (SCL)", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Избыточная доходность рынка $(R_m - R_f)$, %", fontsize=9)
    axes[0].set_ylabel("Избыточная доходность актива $(R_i - R_f)$, %", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[0].grid(True, alpha=0.3, ls="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # SML plot
    mkt_mean_a = df_returns["MKT"].mean() * 252.0 * 100.0
    rf_pct = rf_annual * 100.0
    betas = np.linspace(0.0, 1.6, 50)
    sml = rf_pct + betas * (mkt_mean_a - rf_pct)
    axes[1].plot(betas, sml, color=NAVY, lw=1.8, label="Линия рынка капитала (SML)")
    axes[1].scatter([1.0], [mkt_mean_a], color=NAVY, s=55, marker="D", zorder=5, label="Индекс MKT (β=1,0)")

    for k in ["Asset_A", "Asset_B", "Asset_C"]:
        b = capm_results[k]["beta"]
        ret_a = df_returns[k].mean() * 252.0 * 100.0
        axes[1].scatter([b], [ret_a], color=colors[k], s=65, zorder=5)
        axes[1].annotate(names[k], (b, ret_a), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=colors[k], fontweight="bold")

    axes[1].set_title("Оценка активов относительно линии SML", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Коэффициент систематического риска β", fontsize=9)
    axes[1].set_ylabel("Годовая доходность, %", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[1].grid(True, alpha=0.3, ls="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4.png"), dpi=300)
    plt.close()


def make_fig5_garch(df_returns, garch_b):
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=300)
    r = df_returns["Asset_B"]
    garch_ann = pd.Series(garch_b["sigma_daily"] * np.sqrt(252.0) * 100.0, index=r.index)
    roll21 = r.rolling(21).std() * np.sqrt(252.0) * 100.0

    ax.plot(garch_ann.index, garch_ann, color=CORAL, lw=1.6, label="Условная волатильность GARCH(1,1), % год.")
    ax.plot(roll21.index, roll21, color=STEEL, lw=1.3, ls="--", label="Скользящая историческая волатильность (21 день), % год.")
    ax.axhline(garch_b["uncond_vol_annual"] * 100.0, color=SLATE, lw=1.0, ls=":",
               label=f"Безусловный уровень волатильности ({garch_b['uncond_vol_annual']*100:.1f} %)")

    ax.set_title("Динамика условной годовой волатильности Актива Б по модели GARCH(1,1)", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_xlabel("Торговая дата", fontsize=9.5)
    ax.set_ylabel("Годовая волатильность, %", fontsize=9.5)
    ax.set_ylim(15, 104)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3, ls="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5.png"), dpi=300)
    plt.close()


def make_fig6_mc_paths(S0, K, T, r, sigma, ST_all):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    rng = np.random.default_rng(7)
    steps = 63  # 3 months daily
    dt = T / steps
    n_show = 80
    paths = np.zeros((n_show, steps + 1))
    paths[:, 0] = S0
    for t in range(1, steps + 1):
        Z = rng.standard_normal(n_show)
        paths[:, t] = paths[:, t - 1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z)

    t_grid = np.linspace(0, T * 252, steps + 1)
    for i in range(n_show):
        axes[0].plot(t_grid, paths[i], color=STEEL, alpha=0.25, lw=0.8)
    axes[0].plot(t_grid, paths.mean(axis=0), color=NAVY, lw=2.0, label="Средняя траектория")
    axes[0].axhline(K, color=CORAL, lw=1.4, ls="--", label=f"Страйк K = {K:.0f} руб.")
    axes[0].set_title("Симуляция траекторий GBM (80 реализаций)", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Торговые дни до экспирации", fontsize=9)
    axes[0].set_ylabel("Цена базового актива, руб.", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.3, loc="upper left")
    axes[0].grid(True, alpha=0.3, ls="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].hist(ST_all, bins=45, density=True, color=SLATE, alpha=0.75, edgecolor="white")
    axes[1].axvline(K, color=CORAL, lw=1.6, ls="--", label=f"K = {K:.0f} руб.")
    axes[1].axvline(np.mean(ST_all), color=NAVY, lw=1.6, label=f"E[S_T] = {np.mean(ST_all):.1f} руб.")
    axes[1].set_title("Распределение терминальной цены $S_T$", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Цена $S_T$, руб.", fontsize=9)
    axes[1].set_ylabel("Плотность", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.2)
    axes[1].grid(True, alpha=0.3, ls="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6.png"), dpi=300)
    plt.close()


def make_fig7_convergence(S0, K, T, r, sigma, bs_price):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=300)
    ns = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500]
    crr_prices = [binomial_crr(S0, K, T, r, sigma, N=n, option_type="call") for n in ns]
    axes[0].plot(ns, crr_prices, marker="o", ms=4.5, color=STEEL, lw=1.6, label="Биномиальная модель CRR")
    axes[0].axhline(bs_price, color=CORAL, lw=1.5, ls="--", label=f"Аналитика Блэка-Шоулза ({bs_price:.2f})")
    axes[0].set_title("Сходимость биномиальной модели CRR", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Число шагов дерева N", fontsize=9)
    axes[0].set_ylabel("Цена опциона Call, руб.", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.2)
    axes[0].grid(True, alpha=0.3, ls="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    ms = [1000, 2500, 5000, 10000, 25000, 50000, 100000, 200000]
    mc_std = []
    mc_ant = []
    err_std = []
    err_ant = []
    for m in ms:
        p1, se1, _ = monte_carlo_bs(S0, K, T, r, sigma, M=m, antithetic=False, seed=99)
        p2, se2, _ = monte_carlo_bs(S0, K, T, r, sigma, M=m, antithetic=True, seed=99)
        mc_std.append(p1); err_std.append(1.96 * se1)
        mc_ant.append(p2); err_ant.append(1.96 * se2)

    axes[1].errorbar(ms, mc_std, yerr=err_std, fmt="-o", ms=4, color=SLATE, capsize=3, lw=1.3, label="Обычный Монте-Карло (±95% ДИ)")
    axes[1].errorbar(ms, mc_ant, yerr=err_ant, fmt="-s", ms=4, color=TEAL, capsize=3, lw=1.5, label="Антитетические переменные (±95% ДИ)")
    axes[1].axhline(bs_price, color=CORAL, lw=1.5, ls="--", label=f"Блэк-Шоулз ({bs_price:.2f})")
    axes[1].set_xscale("log")
    axes[1].set_title("Сходимость метода Монте-Карло", fontsize=10.5, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Число траекторий M (лог. шкала)", fontsize=9)
    axes[1].set_ylabel("Цена опциона Call, руб.", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.0)
    axes[1].grid(True, alpha=0.3, ls="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7.png"), dpi=300)
    plt.close()


def make_fig8_greeks(K, T, r, sigma):
    S_grid = np.linspace(0.6 * K, 1.4 * K, 200)
    deltas, gammas, vegas, thetas = [], [], [], []
    for s in S_grid:
        g = black_scholes(s, K, T, r, sigma, "call")
        deltas.append(g["delta"])
        gammas.append(g["gamma"])
        vegas.append(g["vega"])
        thetas.append(g["theta_daily"])

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), dpi=300, sharex=True)
    specs = [
        (axes[0, 0], deltas, "Дельта (Δ = ∂C/∂S)", NAVY),
        (axes[0, 1], gammas, "Гамма (Γ = ∂²C/∂S²)", STEEL),
        (axes[1, 0], vegas, "Вега (ν = ∂C/∂σ)", TEAL),
        (axes[1, 1], thetas, "Дневная Тета (Θ = ∂C/∂t)", CORAL),
    ]
    for ax, vals, title, col in specs:
        ax.plot(S_grid, vals, color=col, lw=1.8)
        ax.axvline(K, color="#7f8c8d", ls="--", lw=1.0)
        ax.set_title(title, fontsize=10, fontweight="bold", color=NAVY)
        ax.grid(True, alpha=0.3, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1, 0].set_xlabel("Цена базового актива S, руб.", fontsize=9)
    axes[1, 1].set_xlabel("Цена базового актива S, руб.", fontsize=9)
    fig.suptitle("Профили коэффициентов чувствительности («греков») европейского опциона Call",
                 fontsize=11, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig8.png"), dpi=300)
    plt.close()


def make_fig9_var_backtest(df_returns, garch_b):
    r = df_returns["Asset_B"].values * 100.0
    idx = df_returns.index
    mu_d = garch_b["mu_daily"] * 100.0
    sig_garch = garch_b["sigma_daily"] * 100.0
    sig_static = np.std(r, ddof=1)

    z95 = stats.norm.ppf(0.05)  # -1.64485
    var_garch = mu_d + z95 * sig_garch
    var_static = mu_d + z95 * sig_static

    exc_garch = r < var_garch
    exc_static = r < var_static

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=300)
    ax.plot(idx, r, color=SLATE, lw=0.7, alpha=0.8, label="Дневная доходность Актива Б, %")
    ax.plot(idx, var_garch, color=CORAL, lw=1.4, label=f"Динамический VaR 95% GARCH(1,1) (пробоев: {exc_garch.sum()})")
    ax.axhline(var_static, color=NAVY, lw=1.4, ls="--", label=f"Статический нормальный VaR 95% (пробоев: {exc_static.sum()})")
    ax.scatter(idx[exc_garch], r[exc_garch], color=CORAL, s=22, zorder=5, label="Пробои GARCH VaR")

    ax.set_title("Бэктестинг дневного 95 % Value-at-Risk на доходностях Актива Б", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_xlabel("Торговая дата", fontsize=9.5)
    ax.set_ylabel("Дневная доходность / VaR, %", fontsize=9.5)
    ax.set_ylim(-13.2, 16.5)
    ax.legend(frameon=False, fontsize=8.2, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3, ls="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig9.png"), dpi=300)
    plt.close()
    return int(exc_garch.sum()), int(exc_static.sum()), float(var_static)


def make_figA1_sensitivity_heatmap(K, T, r):
    S_vals = np.linspace(0.7 * K, 1.3 * K, 60)
    sig_vals = np.linspace(0.15, 0.70, 60)
    Z = np.zeros((len(sig_vals), len(S_vals)))
    for i, sig in enumerate(sig_vals):
        for j, s in enumerate(S_vals):
            Z[i, j] = black_scholes(s, K, T, r, sig, "call")["price"]

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    cs = ax.contourf(S_vals, sig_vals * 100.0, Z, levels=18, cmap="YlGnBu")
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label("Цена опциона Call, руб.", fontsize=9)
    lines = ax.contour(S_vals, sig_vals * 100.0, Z, levels=9, colors="#1a252f", linewidths=0.7, alpha=0.6)
    ax.clabel(lines, inline=True, fontsize=7.5, fmt="%.1f")
    ax.axvline(K, color=CORAL, ls="--", lw=1.2, label=f"Страйк K = {K:.0f} руб.")
    ax.set_title("Зависимость стоимости европейского опциона Call от цены S и волатильности σ",
                 fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Текущая цена базового актива S, руб.", fontsize=9.5)
    ax.set_ylabel("Годовая волатильность σ, %", fontsize=9.5)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figA1.png"), dpi=300)
    plt.close()


def make_figB_algorithm():
    fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(5.0, 6.9, "Алгоритм комплексного моделирования и верификации ценообразования",
            ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY)

    draw_box(ax, 2.0, 5.95, 6.0, 0.65, "1. Формирование и предобработка временных рядов\n(цены закрытия $S_t$, логарифмические доходности $r_t$)",
             facecolor="#e8eef5", edgecolor=NAVY, fontsize=8.8)
    draw_box(ax, 2.0, 4.85, 6.0, 0.68, "2. Оценка параметров и тесты\n(описательная статистика, тест Харке-Бера, CAPM OLS)",
             facecolor="#f7f9fc", edgecolor=STEEL, fontsize=8.8)
    draw_box(ax, 2.0, 3.72, 6.0, 0.72, "3. Калибровка динамической волатильности\n(оптимизация функции правдоподобия GARCH(1,1))",
             facecolor="#f7f9fc", edgecolor=STEEL, fontsize=8.8)

    draw_box(ax, 0.4, 2.25, 2.8, 0.88, "4а. Аналитическая модель\nБлэка-Шоулза-Мертона\n(цена, Δ, Γ, Вега, Тета)",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5)
    draw_box(ax, 3.6, 2.25, 2.8, 0.88, "4б. Биномиальное дерево\nКокса-Росса-Рубинштейна\n(N = 10..500 шагов)",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5)
    draw_box(ax, 6.8, 2.25, 2.8, 0.88, "4в. Стохастическая симуляция\nметодом Монте-Карло\n(антитетические траектории)",
             facecolor="#ffffff", edgecolor=SLATE, fontsize=8.5)

    draw_box(ax, 2.2, 0.85, 5.6, 0.82, "5. Верификация, расчёт VaR / CVaR (95 %, 99 %) и бэктестинг\n(сопоставление ошибок, тест пробоев Купика, отчётность)",
             facecolor="#e8eef5", edgecolor=NAVY, fontsize=8.8)

    arrow_kw = dict(arrowstyle="-|>", color=NAVY, lw=1.2, mutation_scale=12)
    ax.annotate("", xy=(5.0, 5.56), xytext=(5.0, 5.93), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 4.46), xytext=(5.0, 4.83), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.8, 3.16), xytext=(4.2, 3.70), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 3.16), xytext=(5.0, 3.70), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.2, 3.16), xytext=(5.8, 3.70), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.5, 1.70), xytext=(1.8, 2.23), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 1.70), xytext=(5.0, 2.23), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.5, 1.70), xytext=(8.2, 2.23), arrowprops=arrow_kw)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG_DIR, "figB.png"), dpi=300)
    plt.close()


def main():
    df_prices, df_returns, rf_annual, asset_specs = generate_synthetic_market_data()
    rf_daily = rf_annual / 252.0

    # 1. Descriptive statistics
    desc_stats = {}
    for col in ["MKT", "Asset_A", "Asset_B", "Asset_C"]:
        r = df_returns[col].values
        jb_stat, jb_p = stats.jarque_bera(r)
        desc_stats[col] = {
            "S0": float(df_prices[col].iloc[0]),
            "ST": float(df_prices[col].iloc[-1]),
            "mean_daily_pct": float(np.mean(r) * 100.0),
            "std_daily_pct": float(np.std(r, ddof=1) * 100.0),
            "mean_annual_pct": float(np.mean(r) * 252.0 * 100.0),
            "vol_annual_pct": float(np.std(r, ddof=1) * np.sqrt(252.0) * 100.0),
            "skew": float(stats.skew(r)),
            "kurtosis_excess": float(stats.kurtosis(r)),
            "jb_stat": float(jb_stat),
            "jb_p": float(jb_p),
            "min_pct": float(np.min(r) * 100.0),
            "max_pct": float(np.max(r) * 100.0),
        }

    # 2. CAPM OLS
    capm_results = {}
    ex_m = df_returns["MKT"].values - rf_daily
    for col in ["Asset_A", "Asset_B", "Asset_C"]:
        ex_i = df_returns[col].values - rf_daily
        slope, intercept, r_val, p_val, std_err = stats.linregress(ex_m, ex_i)
        n = len(ex_m)
        resid = ex_i - (intercept + slope * ex_m)
        s2 = np.sum(resid ** 2) / (n - 2)
        se_alpha = np.sqrt(s2 * (1.0 / n + np.mean(ex_m) ** 2 / np.sum((ex_m - np.mean(ex_m)) ** 2)))
        t_alpha = intercept / se_alpha
        p_alpha = 2.0 * (1.0 - stats.t.cdf(abs(t_alpha), df=n - 2))
        capm_results[col] = {
            "alpha_daily": float(intercept),
            "alpha_annual_pct": float(intercept * 252.0 * 100.0),
            "t_alpha": float(t_alpha),
            "p_alpha": float(p_alpha),
            "beta": float(slope),
            "se_beta": float(std_err),
            "t_beta": float(slope / std_err),
            "p_beta": float(p_val),
            "r2": float(r_val ** 2),
        }

    # 3. GARCH(1,1)
    garch_results = {}
    for col in ["MKT", "Asset_A", "Asset_B", "Asset_C"]:
        garch_results[col] = fit_garch11(df_returns[col].values)

    # 4. Option pricing experiment on Asset B terminal spot
    S0_opt = round(float(df_prices["Asset_B"].iloc[-1]), 2)
    sigma_opt = round(float(garch_results["Asset_B"]["sigma_daily"][-1] * np.sqrt(252.0)), 4)
    r_opt = rf_annual
    T_days_list = [30, 90, 180]
    strikes = [round(S0_opt * 0.9, 1), round(S0_opt, 1), round(S0_opt * 1.1, 1)]

    option_table = []
    for T_d in T_days_list:
        T_yr = T_d / 252.0
        for K in strikes:
            for opt_type in ["call", "put"]:
                t0 = time.perf_counter()
                bs = black_scholes(S0_opt, K, T_yr, r_opt, sigma_opt, opt_type)
                t_bs = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                crr50 = binomial_crr(S0_opt, K, T_yr, r_opt, sigma_opt, N=50, option_type=opt_type)
                crr200 = binomial_crr(S0_opt, K, T_yr, r_opt, sigma_opt, N=200, option_type=opt_type)
                t_crr = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                mc100k, mc_se, _ = monte_carlo_bs(S0_opt, K, T_yr, r_opt, sigma_opt, M=100000, option_type=opt_type, antithetic=True, seed=42)
                t_mc = (time.perf_counter() - t0) * 1000.0

                option_table.append({
                    "T_days": T_d,
                    "K": K,
                    "type": opt_type,
                    "bs_price": bs["price"],
                    "crr50": crr50,
                    "crr200": crr200,
                    "crr200_err": abs(crr200 - bs["price"]),
                    "mc100k": mc100k,
                    "mc_se": mc_se,
                    "mc_err": abs(mc100k - bs["price"]),
                    "delta": bs["delta"],
                    "gamma": bs["gamma"],
                    "vega": bs["vega"],
                    "theta_daily": bs["theta_daily"],
                    "t_bs_ms": t_bs,
                    "t_crr_ms": t_crr,
                    "t_mc_ms": t_mc,
                })

    # Reference ATM 90-day Call for plots
    K_atm = round(S0_opt, 1)
    T_90 = 90 / 252.0
    bs_atm_call = black_scholes(S0_opt, K_atm, T_90, r_opt, sigma_opt, "call")
    _, _, ST_atm = monte_carlo_bs(S0_opt, K_atm, T_90, r_opt, sigma_opt, M=100000, option_type="call", antithetic=True, seed=42)

    # Monte Carlo convergence table for Appendix A
    mc_conv_rows = []
    for m in [1000, 5000, 10000, 50000, 100000, 250000]:
        p_s, se_s, _ = monte_carlo_bs(S0_opt, K_atm, T_90, r_opt, sigma_opt, M=m, antithetic=False, seed=77)
        p_a, se_a, _ = monte_carlo_bs(S0_opt, K_atm, T_90, r_opt, sigma_opt, M=m, antithetic=True, seed=77)
        mc_conv_rows.append({
            "M": m,
            "bs": bs_atm_call["price"],
            "std_price": p_s,
            "std_se": se_s,
            "std_abs_err": abs(p_s - bs_atm_call["price"]),
            "ant_price": p_a,
            "ant_se": se_a,
            "ant_abs_err": abs(p_a - bs_atm_call["price"]),
            "variance_reduction": (se_s / se_a) ** 2 if se_a > 0 else 1.0,
        })

    # 5. Risk metrics VaR & CVaR across assets (daily, % of portfolio)
    risk_table = []
    for col in ["Asset_A", "Asset_B", "Asset_C"]:
        r_pct = df_returns[col].values * 100.0
        mu_p = np.mean(r_pct)
        sd_p = np.std(r_pct, ddof=1)
        sig_last = garch_results[col]["sigma_daily"][-1] * 100.0

        for conf in [0.95, 0.99]:
            alpha_q = 1.0 - conf
            z_q = stats.norm.ppf(alpha_q)
            var_param = -(mu_p + z_q * sd_p)
            cvar_param = -mu_p + sd_p * stats.norm.pdf(z_q) / alpha_q

            q_hist = np.quantile(r_pct, alpha_q)
            var_hist = -q_hist
            cvar_hist = -np.mean(r_pct[r_pct <= q_hist])

            var_garch_next = -(mu_p + z_q * sig_last)

            rng_v = np.random.default_rng(101)
            sim_r = mu_p + sig_last * rng_v.standard_normal(100000)
            q_mc = np.quantile(sim_r, alpha_q)
            var_mc = -q_mc
            cvar_mc = -np.mean(sim_r[sim_r <= q_mc])

            risk_table.append({
                "asset": col,
                "conf_pct": int(conf * 100),
                "var_param": float(var_param),
                "cvar_param": float(cvar_param),
                "var_hist": float(var_hist),
                "cvar_hist": float(cvar_hist),
                "var_garch": float(var_garch_next),
                "var_mc": float(var_mc),
                "cvar_mc": float(cvar_mc),
            })

    # Generate all figures
    make_fig1_conceptual_diagram()
    make_fig2_prices_returns(df_prices, df_returns)
    make_fig3_return_distribution(df_returns["Asset_B"].values)
    make_fig4_capm(df_returns, rf_annual, capm_results)
    make_fig5_garch(df_returns, garch_results["Asset_B"])
    make_fig6_mc_paths(S0_opt, K_atm, T_90, r_opt, sigma_opt, ST_atm)
    make_fig7_convergence(S0_opt, K_atm, T_90, r_opt, sigma_opt, bs_atm_call["price"])
    make_fig8_greeks(K_atm, T_90, r_opt, sigma_opt)
    exc_garch, exc_static, var_static_95 = make_fig9_var_backtest(df_returns, garch_results["Asset_B"])
    make_figA1_sensitivity_heatmap(K_atm, T_90, r_opt)
    make_figB_algorithm()

    # Kupiec POF test for Asset B 95% VaR
    n_obs = len(df_returns)
    p0 = 0.05
    def kupiec_lr(x, n, p):
        p_hat = x / n
        if x == 0:
            return 2.0 * n * np.log(1.0 / (1.0 - p))
        lr = -2.0 * (x * np.log(p / p_hat) + (n - x) * np.log((1.0 - p) / (1.0 - p_hat)))
        return float(lr)

    lr_g = kupiec_lr(exc_garch, n_obs, p0)
    lr_s = kupiec_lr(exc_static, n_obs, p0)

    garch_summary = {k: {kk: vv for kk, vv in v.items() if kk != "sigma_daily"} for k, v in garch_results.items()}
    for k in garch_summary:
        garch_summary[k]["last_vol_annual_pct"] = float(garch_results[k]["sigma_daily"][-1] * np.sqrt(252.0) * 100.0)

    results = {
        "n_days": n_obs,
        "rf_annual_pct": rf_annual * 100.0,
        "desc_stats": desc_stats,
        "capm_results": capm_results,
        "garch_summary": garch_summary,
        "option_params": {"S0": S0_opt, "K_atm": K_atm, "sigma_opt_pct": sigma_opt * 100.0, "r_pct": r_opt * 100.0},
        "bs_atm_90d_call": bs_atm_call,
        "option_table": option_table,
        "mc_conv_rows": mc_conv_rows,
        "risk_table": risk_table,
        "backtest_asset_b_95": {
            "n_obs": n_obs,
            "expected_exc": n_obs * 0.05,
            "exc_garch": exc_garch,
            "exc_garch_pct": exc_garch / n_obs * 100.0,
            "kupiec_lr_garch": lr_g,
            "kupiec_p_garch": float(1.0 - stats.chi2.cdf(lr_g, df=1)),
            "exc_static": exc_static,
            "exc_static_pct": exc_static / n_obs * 100.0,
            "kupiec_lr_static": lr_s,
            "kupiec_p_static": float(1.0 - stats.chi2.cdf(lr_s, df=1)),
            "var_static_95_pct": float(-var_static_95),
        },
    }

    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("Modeling complete. Results saved to results.json and 11 figures generated.")


if __name__ == "__main__":
    main()
