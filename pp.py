"""Grid-impact module sketch.

Question: how many years can aggregated load shifting defer a transformer
reinforcement, and how much does rebound reduce that deferral?

Status: the pandapower parts are UNTESTED (written without pandapower
installed). Check function names against your pandapower version.
All cost figures are normalised: capex = 1.0 means one reinforcement.
"""
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

STEPS = 96                     # 15-minute steps per day
DT_H = 0.25
HOURS = np.arange(STEPS) * DT_H


def base_profile(peak_kw, rng):
    """Synthetic daily load per load (kW), evening and morning peaks. Replace with real or public profiles."""
    shape = (0.35
             + 0.65 * np.exp(-0.5 * ((HOURS - 19.0) / 2.5) ** 2)
             + 0.25 * np.exp(-0.5 * ((HOURS - 7.5) / 1.5) ** 2))
    shape = shape / shape.max()
    noise = 1 + 0.05 * rng.standard_normal((STEPS, len(peak_kw)))
    return shape[:, None] * np.asarray(peak_kw)[None, :] * noise


def make_flex(base_kw, share=0.2, window=(17, 21), rebound_share=0.3,
              rebound_hours=2.0, night=(23, 5), delivered=True):
    """Flexibility plan in kW per step and load (negative = reduction).

    Energy cut in the window is recovered partly right after the window
    (rebound, the synchronisation effect) and partly at night.
    To use real controller output, replace this with load_flex_csv().
    """
    flex = np.zeros_like(base_kw)
    if not delivered or share == 0:
        return flex
    in_win = (HOURS >= window[0]) & (HOURS < window[1])
    cut = base_kw * share * in_win[:, None]
    flex -= cut
    energy = cut.sum(axis=0) * DT_H                       # kWh shifted per load
    reb = (HOURS >= window[1]) & (HOURS < window[1] + rebound_hours)
    night_mask = (HOURS >= night[0]) | (HOURS < night[1])
    flex += (energy * rebound_share / (reb.sum() * DT_H))[None, :] * reb[:, None]
    flex += (energy * (1 - rebound_share) / (night_mask.sum() * DT_H))[None, :] * night_mask[:, None]
    return flex


def load_flex_csv(path):
    """Expected: 96 rows (15-min steps) x n_loads columns, kW, negative = reduction."""
    return pd.read_csv(path, header=None).to_numpy(dtype=float)


def run_day(net, load_kw, pf=0.95):
    """Run a power flow for each step and return transformer, line and voltage results."""
    tan_phi = np.tan(np.arccos(pf))
    rows = []
    for t in range(STEPS):
        net.load["p_mw"] = load_kw[t] / 1000.0
        net.load["q_mvar"] = net.load["p_mw"] * tan_phi
        pp.runpp(net, numba=False)
        rows.append((net.res_trafo.loading_percent.max(),
                     net.res_line.loading_percent.max(),
                     net.res_bus.vm_pu.min()))
    return pd.DataFrame(rows, columns=["trafo_pct", "line_pct", "vmin_pu"], index=HOURS)


def sweep(net, peak_kw, growth_grid, flex_kwargs, seed=1):
    """Compare with and without flexibility over a range of demand growth factors."""
    rows = []
    for g in growth_grid:
        base = base_profile(np.asarray(peak_kw) * g, np.random.default_rng(seed))
        r0 = run_day(net, base)
        r1 = run_day(net, base + make_flex(base, **flex_kwargs))
        rows.append(dict(growth=g,
                         trafo_noflex=r0.trafo_pct.max(),
                         trafo_flex=r1.trafo_pct.max(),
                         peak_hour_flex=r1.trafo_pct.idxmax()))
    return pd.DataFrame(rows)


def first_crossing(df, col, limit=100.0):
    over = df[df[col] > limit]
    return over["growth"].iloc[0] if len(over) else np.nan


def deferral_value(g_noflex, g_flex, annual_growth=0.03, capex=1.0, disc=0.04):
    """Years of deferral and the present-value saving (share of one reinforcement)."""
    years = np.log(g_flex / g_noflex) / np.log(1 + annual_growth)
    return years, capex * (1 - (1 + disc) ** (-years))


if __name__ == "__main__":
    net = pn.create_cigre_network_lv()
    peak_kw = net.load["p_mw"].to_numpy() * 1000.0
    grid = np.arange(1.0, 6.01, 0.25)

    scenarios = {
        "low rebound": dict(share=0.2, rebound_share=0.2),
        "high rebound": dict(share=0.2, rebound_share=0.8),
    }
    for label, kw in scenarios.items():
        res = sweep(net, peak_kw, grid, kw)
        g0 = first_crossing(res, "trafo_noflex")
        g1 = first_crossing(res, "trafo_flex")
        print(f"\n{label}: crossing without flex = {g0}, with flex = {g1}")
        if not np.isnan(g0) and not np.isnan(g1):
            years, saving = deferral_value(g0, g1)
            print(f"deferral = {years:.1f} years, saving = {saving:.2f} x reinforcement capex")
        print(res.round(1).to_string(index=False))