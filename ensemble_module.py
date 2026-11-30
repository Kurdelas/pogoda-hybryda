import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import griddata

ENS_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
ALPHA_MAP = {4: 0.45, 5: 0.60, 6: 0.75, 7: 0.85}


def _pobierz_ens(pts_list, model_name, forecast_days, chunk_size=6):
    wyniki = []
    for i in range(0, len(pts_list), chunk_size):
        chunk = pts_list[i:i + chunk_size]
        params = {
            "latitude": ",".join(str(round(float(p[0]), 3)) for p in chunk),
            "longitude": ",".join(str(round(float(p[1]), 3)) for p in chunk),
            "timezone": "UTC",
            "hourly": "temperature_2m",
            "models": model_name,
            "forecast_days": forecast_days,
        }
        for proba in range(1, 5):
            try:
                r = requests.get(ENS_URL, params=params, timeout=(15, 60))
            except requests.exceptions.RequestException as e:
                print(f"[Wiązki {model_name}] Timeout/sieć ({e}), czekam 12 s (próba {proba})...")
                time.sleep(12)
                continue
            if r.status_code == 200:
                payload = r.json()
                wyniki.extend([payload] if isinstance(payload, dict) else payload)
                break
            if r.status_code == 429:
                print(f"[Wiązki {model_name}] Limit 429, czekam 65 s (próba {proba})...")
                time.sleep(65)
            elif r.status_code >= 500:
                print(f"[Wiązki {model_name}] Błąd {r.status_code}, czekam 12 s (próba {proba})...")
                time.sleep(12)
            else:
                r.raise_for_status()
        else:
            raise RuntimeError(f"Nie udało się pobrać wiązek {model_name}")
        time.sleep(1.5)
    return wyniki


def _parsuj_dziennie(item):
    h = pd.DataFrame(item["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    cols = [c for c in h.columns if c.startswith("temperature_2m")]
    sub = h[cols].apply(pd.to_numeric, errors="coerce")
    return {"tmax": sub.resample("D").max(), "tmin": sub.resample("D").min()}


def _statystyki(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return None
    s = np.sort(v)
    k = max(1, int(round(0.15 * len(s))))
    trimmed = s[k:-k] if len(s) > 2 * k else s
    p10, p25, med, p75, p90 = np.percentile(s, [10, 25, 50, 75, 90])
    mean_all = float(np.mean(s))
    return {
        "n": int(len(s)),
        "trim": float(np.mean(trimmed)),
        "med": float(med),
        "iqr": float(p75 - p25),
        "p10": float(p10),
        "p25": float(p25),
        "p75": float(p75),
        "p90": float(p90),
        "skew": float(mean_all - med),
    }


def _bezpieczny_pobor(pts_list, model_name, forecast_days):
    try:
        raw = _pobierz_ens(pts_list, model_name, forecast_days)
        return [_parsuj_dziennie(x) for x in raw]
    except Exception as e:
        print(f"[Wiązki] Pominięto {model_name}: {e}")
        return None


def pobierz_wiazki_bezpiecznie(punkty, miasta, miasta_wykres):
    try:
        if len(punkty) == 99:
            anchor_idx = [r * 11 + c for r in (0, 3, 5, 8) for c in (0, 3, 7, 10)]
        else:
            anchor_idx = np.linspace(0, len(punkty) - 1, min(16, len(punkty)), dtype=int).tolist()
        anchor_pts = [punkty[i] for i in anchor_idx]
        city_pts = [(miasta[m][0], miasta[m][1]) for m in miasta_wykres]

        print("[Wiązki 1/2] Pobieram ECMWF ENS, GEFS i ICON-EPS dla filtra siatki (16 pkt)...")
        anchors = {
            "ecmwf": _bezpieczny_pobor(anchor_pts, "ecmwf_ifs025", 8),
            "gfs":   _bezpieczny_pobor(anchor_pts, "gfs_seamless", 8),
            "icon":  _bezpieczny_pobor(anchor_pts, "icon_seamless", 7),
        }

        print("[Wiązki 2/2] Pobieram wiązki 14-dniowe (ECMWF ENS + GEFS) dla 5 miast...")
        cities_14d = {
            "ecmwf": _bezpieczny_pobor(city_pts, "ecmwf_ifs025", 15),
            "gfs":   _bezpieczny_pobor(city_pts, "gfs_seamless", 15),
        }

        return {
            "anchor_idx": anchor_idx,
            "anchors": anchors,
            "cities_order": list(miasta_wykres),
            "cities_14d": cities_14d,
        }
    except Exception as e:
        print(f"[Wiązki] Ostrzeżenie — pomijam cały moduł wiązek ({e})")
        return None


def _interp_kotwice(anchor_xy, vals, all_xy):
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if ok.sum() < 4:
        return np.full(len(all_xy), np.nan)
    out = griddata(anchor_xy[ok], vals[ok], all_xy, method="linear")
    miss = ~np.isfinite(out)
    if miss.any():
        out[miss] = griddata(anchor_xy[ok], vals[ok], all_xy[miss], method="nearest")
    return out


def filtruj_nwp_wiazkami(df_g, key, target_date, lead_days, ens_data, use_icon):
    df_g[f"ecmwf_{key}_raw"] = df_g[f"ecmwf_{key}"].copy()
    df_g[f"gfs_{key}_raw"] = df_g[f"gfs_{key}"].copy()
    if use_icon:
        df_g[f"icon_{key}_raw"] = df_g[f"icon_{key}"].copy()

    if not ens_data:
        return None

    anchor_idx = ens_data["anchor_idx"]
    anchor_xy = np.column_stack([df_g["lon"].values[anchor_idx], df_g["lat"].values[anchor_idx]])
    all_xy = np.column_stack([df_g["lon"].values, df_g["lat"].values])

    alpha = ALPHA_MAP.get(lead_days, 0.0)
    modele = ["ecmwf", "gfs", "icon"] if use_icon else ["ecmwf", "gfs"]

    if alpha > 0.0:
        for m_name in modele:
            ens_list = ens_data["anchors"].get(m_name)
            if not ens_list:
                continue
            deltas = np.full(len(anchor_idx), np.nan)
            for i, row_idx in enumerate(anchor_idx):
                d_df = ens_list[i][key]
                if target_date not in d_df.index:
                    continue
                st = _statystyki(d_df.loc[target_date].to_numpy(dtype=float))
                det_val = float(df_g.at[row_idx, f"{m_name}_{key}"])
                if not st or not np.isfinite(det_val):
                    continue
                if det_val > st["p75"]:
                    clean = min(st["p90"], st["p75"] + (1.0 - alpha) * (det_val - st["p75"]))
                elif det_val < st["p25"]:
                    clean = max(st["p10"], st["p25"] - (1.0 - alpha) * (st["p25"] - det_val))
                else:
                    clean = det_val
                deltas[i] = clean - det_val

            delta_grid = _interp_kotwice(anchor_xy, deltas, all_xy)
            delta_grid = np.where(np.isfinite(delta_grid), delta_grid, 0.0)
            df_g[f"{m_name}_{key}"] = df_g[f"{m_name}_{key}"] + delta_grid

            max_i = int(np.argmax(np.abs(delta_grid)))
            if abs(delta_grid[max_i]) >= 0.15:
                print(
                    f"  [Filtr wiązek] D+{lead_days} {key.upper()} {m_name.upper()}: "
                    f"śr. {delta_grid.mean():+.2f}°C (max {delta_grid[max_i]:+.2f}°C)"
                )

        if use_icon:
            df_g["icon_minus_ecmwf"] = df_g[f"icon_{key}"] - df_g[f"ecmwf_{key}"]

    # Zbiorcze statystyki super-ensemble (wszystkie wiązki razem) pod historię ML
    stat_keys = ["trim", "med", "iqr", "p10", "p90", "skew"]
    anchor_stats = {k: np.full(len(anchor_idx), np.nan) for k in stat_keys}
    for i in range(len(anchor_idx)):
        wszystkie = []
        for m_name in modele:
            ens_list = ens_data["anchors"].get(m_name)
            if ens_list and target_date in ens_list[i][key].index:
                wszystkie.append(ens_list[i][key].loc[target_date].to_numpy(dtype=float))
        if wszystkie:
            st = _statystyki(np.concatenate(wszystkie))
            if st:
                for k in stat_keys:
                    anchor_stats[k][i] = st[k]

    return {k: _interp_kotwice(anchor_xy, anchor_stats[k], all_xy) for k in stat_keys}


def _punkt(pts, arr, mlo, mla):
    arr = np.asarray(arr, dtype=float)
    if not np.isfinite(arr).any():
        return np.nan
    val = float(griddata(pts, arr, (mlo, mla), method="cubic"))
    if not np.isfinite(val):
        val = float(griddata(pts, arr, (mlo, mla), method="linear"))
    return round(val, 2) if np.isfinite(val) else np.nan


def dopisz_wiersze_historii(hist_rows, dzis, target_date, lead_days, key, miasta, pts, df_g, m_vals, ens_grid, use_icon):
    for m, (mla, mlo, *_) in miasta.items():
        ec_f = _punkt(pts, df_g[f"ecmwf_{key}"].values, mlo, mla)
        gf_f = _punkt(pts, df_g[f"gfs_{key}"].values, mlo, mla)
        ic_f = _punkt(pts, df_g[f"icon_{key}"].values, mlo, mla) if use_icon else np.nan

        ec_r = _punkt(pts, df_g[f"ecmwf_{key}_raw"].values, mlo, mla)
        gf_r = _punkt(pts, df_g[f"gfs_{key}_raw"].values, mlo, mla)
        ic_r = _punkt(pts, df_g[f"icon_{key}_raw"].values, mlo, mla) if use_icon else np.nan

        row = {
            "run_date": dzis.strftime("%Y-%m-%d"),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "lead_days": lead_days,
            "metric": key,
            "city": m,
            "boreash": m_vals[m]["temp"],
            "ecmwf": ec_f,
            "gfs": gf_f,
            "icon": ic_f,
            "ecmwf_raw": ec_r,
            "gfs_raw": gf_r,
            "icon_raw": ic_r,
        }

        if ens_grid:
            for sk in ("trim", "med", "iqr", "p10", "p90", "skew"):
                row[f"ens_{sk}"] = _punkt(pts, ens_grid[sk], mlo, mla)
            raw_vals = [x for x in (ec_r, gf_r, ic_r) if np.isfinite(x)]
            raw_mean = float(np.mean(raw_vals)) if raw_vals else np.nan
            row["det_minus_ens"] = (
                round(raw_mean - row["ens_med"], 2)
                if np.isfinite(raw_mean) and np.isfinite(row["ens_med"])
                else np.nan
            )
        else:
            for sk in ("trim", "med", "iqr", "p10", "p90", "skew"):
                row[f"ens_{sk}"] = np.nan
            row["det_minus_ens"] = np.nan

        hist_rows.append(row)


def _rysuj_wiazki_14d(dzis, ens_data, maps_dir, czas_str):
    if not ens_data:
        return
    c14 = ens_data.get("cities_14d", {})
    if not c14.get("ecmwf") and not c14.get("gfs"):
        return

    miasta_lista = ens_data["cities_order"]
    dni = [dzis + pd.Timedelta(days=d) for d in range(1, 15)]
    x = np.arange(1, 15)
    x_lbl = [d.strftime("%d.%m") for d in dni]

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="#f8fafc")
    axes_flat = axes.flatten()

    pl_tmax_all = [[] for _ in range(14)]
    pl_tmin_all = [[] for _ in range(14)]

    for c_idx, miasto in enumerate(miasta_lista[:5]):
        ax = axes_flat[c_idx]
        ax.set_facecolor("#ffffff")

        for metric, col_line, col_band, lbl in [
            ("tmax", "#ea580c", "#fb923c", "Tmax (dzień)"),
            ("tmin", "#2563eb", "#60a5fa", "Tmin (noc)"),
        ]:
            trim_s, p25_s, p75_s, p10_s, p90_s = [], [], [], [], []
            macierz = []
            for d_i, dt in enumerate(dni):
                vals = []
                for mod in ("ecmwf", "gfs"):
                    mlist = c14.get(mod)
                    if mlist and dt in mlist[c_idx][metric].index:
                        vals.append(mlist[c_idx][metric].loc[dt].to_numpy(dtype=float))
                if vals:
                    comb = np.concatenate(vals)
                    comb = comb[np.isfinite(comb)]
                else:
                    comb = np.array([])

                st = _statystyki(comb)
                if st:
                    trim_s.append(st["trim"]); p25_s.append(st["p25"]); p75_s.append(st["p75"])
                    p10_s.append(st["p10"]); p90_s.append(st["p90"])
                    if metric == "tmax":
                        pl_tmax_all[d_i].append(comb)
                    else:
                        pl_tmin_all[d_i].append(comb)
                else:
                    for lst in (trim_s, p25_s, p75_s, p10_s, p90_s):
                        lst.append(np.nan)
                macierz.append(comb)

            # Tło: pełny rozrzut P10-P90 + rdzeń P25-P75 + cienkie spaghetti (próbka 24 wiązek)
            ax.fill_between(x, p10_s, p90_s, color=col_band, alpha=0.14)
            ax.fill_between(x, p25_s, p75_s, color=col_band, alpha=0.30)

            min_m = min((len(a) for a in macierz if len(a) > 0), default=0)
            if min_m >= 10:
                idx_sample = np.linspace(0, min_m - 1, min(24, min_m), dtype=int)
                for m_i in idx_sample:
                    ys = [a[m_i] if len(a) > m_i else np.nan for a in macierz]
                    ax.plot(x, ys, color=col_line, alpha=0.09, linewidth=0.7)

            ax.plot(x, trim_s, "o-", color=col_line, linewidth=2.3, markersize=4.2, label=lbl)

        ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.axvline(7.5, color="#475569", linestyle=":", linewidth=1.3, alpha=0.8)
        ax.set_title(f"{miasto} — wiązki ECMWF ENS + GEFS (14 dni)", fontsize=11, fontweight="bold")
        ax.set_xticks(x[::2])
        ax.set_xticklabels(x_lbl[::2], fontsize=8.5, rotation=25)
        ax.set_ylabel("Temperatura [°C]", fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="best", frameon=True)

    # 6. panel: średnia dla Polski + % wiązek z mrozem w nocy (Tmin <= 0°C)
    ax6 = axes_flat[5]
    ax6.set_facecolor("#ffffff")
    pl_tx, pl_tx10, pl_tx90 = [], [], []
    pl_tn, pl_tn10, pl_tn90, frost_prob = [], [], [], []
    for d_i in range(14):
        cx = np.concatenate(pl_tmax_all[d_i]) if pl_tmax_all[d_i] else np.array([])
        cn = np.concatenate(pl_tmin_all[d_i]) if pl_tmin_all[d_i] else np.array([])
        sx, sn = _statystyki(cx), _statystyki(cn)
        pl_tx.append(sx["trim"] if sx else np.nan)
        pl_tx10.append(sx["p10"] if sx else np.nan)
        pl_tx90.append(sx["p90"] if sx else np.nan)
        pl_tn.append(sn["trim"] if sn else np.nan)
        pl_tn10.append(sn["p10"] if sn else np.nan)
        pl_tn90.append(sn["p90"] if sn else np.nan)
        frost_prob.append(float(np.mean(cn <= 0.0) * 100.0) if len(cn) > 0 else np.nan)

    ax6_r = ax6.twinx()
    ax6_r.bar(x, frost_prob, width=0.55, color="#93c5fd", alpha=0.25, label="Szansa mrozu nocą [%]")
    ax6_r.set_ylim(0, 105)
    ax6_r.set_ylabel("Wiązki z Tmin ≤ 0°C [%]", fontsize=8.5, color="#1d4ed8")
    ax6_r.tick_params(axis="y", labelsize=8, colors="#1d4ed8")

    ax6.fill_between(x, pl_tx10, pl_tx90, color="#fb923c", alpha=0.16)
    ax6.fill_between(x, pl_tn10, pl_tn90, color="#60a5fa", alpha=0.16)
    ax6.plot(x, pl_tx, "o-", color="#ea580c", linewidth=2.4, markersize=4.5, label="Polska Tmax (trim)")
    ax6.plot(x, pl_tn, "o-", color="#2563eb", linewidth=2.4, markersize=4.5, label="Polska Tmin (trim)")
    ax6.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.6)
    ax6.axvline(7.5, color="#475569", linestyle=":", linewidth=1.3, alpha=0.8)
    ax6.set_title("Polska (5 miast) — trend 14 dni i szansa mrozu", fontsize=11, fontweight="bold")
    ax6.set_xticks(x[::2])
    ax6.set_xticklabels(x_lbl[::2], fontsize=8.5, rotation=25)
    ax6.set_ylabel("Temperatura [°C]", fontsize=9, fontweight="bold")
    ax6.grid(True, linestyle="--", alpha=0.35)
    ax6.legend(fontsize=8, loc="upper left", frameon=True)

    fig.suptitle(
        f"Boreash ML — Trend 14-dniowy z wiązek ECMWF ENS (51) + GEFS (31)  |  Linia = średnia ucinana (bez 30% skrajnych)  |  {czas_str}",
        fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(maps_dir) / "mapa_wiazki_14dni.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wygenerowano planszę wiązek 14-dniowych: {out_path}")


def zapisz_historie_i_wykres_14d(hist_rows, dzis, ens_data, maps_dir, czas_str):
    if hist_rows:
        hist_dir = Path("history")
        hist_dir.mkdir(exist_ok=True)
        hist_path = hist_dir / "forecasts.csv"
        df_new = pd.DataFrame(hist_rows)
        if hist_path.exists():
            df_hist = pd.concat([pd.read_csv(hist_path), df_new], ignore_index=True)
        else:
            df_hist = df_new
        df_hist = df_hist.drop_duplicates(
            subset=["run_date", "target_date", "lead_days", "metric", "city"],
            keep="last",
        )
        cutoff = (dzis - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        df_hist = df_hist[df_hist["target_date"] >= cutoff]
        df_hist.to_csv(hist_path, index=False)
        print(f"Zapisano historię prognoz + statystyki wiązek: {len(df_hist)} wierszy w {hist_path}")

    try:
        _rysuj_wiazki_14d(dzis, ens_data, maps_dir, czas_str)
    except Exception as e:
        print(f"[Wiązki] Błąd rysowania wykresu 14-dniowego: {e}")
