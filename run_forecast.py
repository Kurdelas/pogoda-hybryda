import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import lightgbm as lgb
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import shapely
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata
import ensemble_module as ens

DOCS_DIR = Path("docs")
MAPS_DIR = DOCS_DIR / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)

LATS = np.linspace(48.8, 55.1, 9)
LONS = np.linspace(13.8, 24.4, 11)
PUNKTY = [(round(float(la), 3), round(float(lo), 3)) for la in LATS for lo in LONS]

HOURLY_BASE = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "pressure_msl", "cloud_cover", "wind_speed_10m",
    "wind_direction_10m", "snow_depth",
]

MIASTA = {
    "Gdańsk":    (54.35, 18.65, -0.05, -0.18, "center", "top"),
    "Szczecin":  (53.43, 14.55,  0.22, -0.04, "left",   "center"),
    "Olsztyn":   (53.78, 20.48,  0.00,  0.14, "center", "bottom"),
    "Białystok": (53.13, 23.16, -0.18,  0.10, "right",  "bottom"),
    "Poznań":    (52.41, 16.93,  0.00,  0.14, "center", "bottom"),
    "Warszawa":  (52.23, 21.01,  0.00,  0.14, "center", "bottom"),
    "Wrocław":   (51.11, 17.04,  0.00,  0.14, "center", "bottom"),
    "Lublin":    (51.25, 22.57, -0.08,  0.14, "center", "bottom"),
    "Katowice":  (50.26, 19.02, -0.18,  0.10, "right",  "bottom"),
    "Kraków":    (50.06, 19.94,  0.16,  0.08, "left",   "bottom"),
    "Rzeszów":   (50.04, 22.00,  0.00,  0.14, "center", "bottom"),
    "Zakopane":  (49.30, 19.95,  0.14,  0.14, "left",   "bottom"),
}

MIASTA_WYKRES = ["Gdańsk", "Poznań", "Warszawa", "Kraków", "Zakopane"]
KOLORY_WYKRES = {
    "Gdańsk":   "#0284c7",
    "Poznań":   "#16a34a",
    "Warszawa": "#dc2626",
    "Kraków":   "#d97706",
    "Zakopane": "#7c3aed",
}

T_MIN_ABS, T_MAX_ABS = -24.0, 36.0
STOPS_TEMP = [
    (0.000, "#3b0764"), (0.133, "#312e81"), (0.233, "#1d4ed8"),
    (0.317, "#0284c7"), (0.367, "#7dd3fc"), (0.400, "#f0f9ff"),
    (0.467, "#86efac"), (0.567, "#fde047"), (0.700, "#fb923c"),
    (0.833, "#dc2626"), (1.000, "#7f1d1d"),
]
FULL_TEMP_CMAP = LinearSegmentedColormap.from_list("meteo_temp", STOPS_TEMP)


def wytnij_palete(vmin: int, vmax: int) -> LinearSegmentedColormap:
    c0 = np.clip((vmin - T_MIN_ABS) / (T_MAX_ABS - T_MIN_ABS), 0.0, 1.0)
    c1 = np.clip((vmax - T_MIN_ABS) / (T_MAX_ABS - T_MIN_ABS), 0.0, 1.0)
    return LinearSegmentedColormap.from_list("slice", FULL_TEMP_CMAP(np.linspace(c0, c1, 256)))


def pobierz_paczki(punkty_lista, extra_params, chunk_size=33):
    url = "https://api.open-meteo.com/v1/forecast"
    wyniki = []
    for i in range(0, len(punkty_lista), chunk_size):
        chunk = punkty_lista[i:i + chunk_size]
        params = {
            "latitude":  ",".join(str(p[0]) for p in chunk),
            "longitude": ",".join(str(p[1]) for p in chunk),
            "timezone":  "UTC",
            **extra_params,
        }
        for proba in range(1, 6):
            try:
                r = requests.get(url, params=params, timeout=(15, 60))
            except requests.exceptions.RequestException as e:
                print(f"Błąd sieci/timeout ({e}), czekam 15 s (próba {proba})...")
                time.sleep(15)
                continue
            if r.status_code == 200:
                payload = r.json()
                wyniki.extend([payload] if isinstance(payload, dict) else payload)
                break
            if r.status_code == 429:
                print(f"Limit API (429), czekam 65 s (próba {proba})...")
                time.sleep(65)
            elif r.status_code >= 500:
                print(f"Błąd serwera Open-Meteo ({r.status_code}), czekam 15 s (próba {proba})...")
                time.sleep(15)
            else:
                r.raise_for_status()
        else:
            raise RuntimeError("Przekroczono liczbę prób pobierania z Open-Meteo.")
        time.sleep(1.2)
    return wyniki


def dzienne_extrema_nwp(item):
    h = pd.DataFrame(item["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    col = [c for c in h.columns if "temperature_2m" in c][0]
    s = pd.to_numeric(h.set_index("time")[col], errors="coerce")
    return s.resample("D").max(), s.resample("D").min()


def wczytaj_klimat(path_str: str):
    with open(path_str, "r", encoding="utf-8") as f:
        cref = json.load(f)
    m_lat   = np.array([m["lat"] for m in cref["miasta"]])
    m_lon   = np.array([m["lon"] for m in cref["miasta"]])
    m_elev  = np.array([m["elevation"] for m in cref["miasta"]])
    m_names = [m["punkt"] for m in cref["miasta"]]
    norma   = cref["norma"]
    trend   = cref["trend"]

    def oblicz(lat, lon, elev, data_ts):
        doy, m, y = str(min(data_ts.dayofyear, 365)), str(data_ts.month), data_ts.year
        dist = np.hypot(lat - m_lat, lon - m_lon) + 1e-6
        w = 1.0 / (dist ** 2)
        w /= w.sum()
        bazy = np.array([
            norma[p][doy] + np.clip(trend[p][m], -0.045, 0.045) * (y - 2015)
            for p in m_names
        ])
        elev_idw = np.sum(w * m_elev)
        return float(np.sum(w * bazy) - 0.0065 * (elev - elev_idw))

    return oblicz


def main():
    teraz_pl = datetime.now(ZoneInfo("Europe/Warsaw"))
    czas_str = teraz_pl.strftime("%d.%m.%Y %H:%M")
    dzis = pd.Timestamp.now("UTC").normalize().tz_localize(None)
    print(f"Start pipeline'u 7-dniowego Tmax + Tmin (IMGW) | {czas_str} | UTC: {dzis.strftime('%Y-%m-%d')}")

    baza_tmax = wczytaj_klimat("models/climate_ref_tmax.json")
    baza_tmin = wczytaj_klimat("models/climate_ref_tmin.json")

    print("[1/4] Pobieram warunki bazowe z ostatnich 2 dni...")
    raw_obs = pobierz_paczki(PUNKTY, {"past_days": 2, "forecast_days": 2, "hourly": ",".join(HOURLY_BASE)})
    print("[2/4] Pobieram ECMWF IFS (9 dni)...")
    raw_ecmwf = pobierz_paczki(PUNKTY, {"forecast_days": 9, "hourly": "temperature_2m", "models": "ecmwf_ifs025"})
    print("[3/4] Pobieram GFS (9 dni)...")
    raw_gfs = pobierz_paczki(PUNKTY, {"forecast_days": 9, "hourly": "temperature_2m", "models": "gfs_seamless"})
    print("[4/4] Pobieram ICON (8 dni)...")
    raw_icon = pobierz_paczki(PUNKTY, {"forecast_days": 8, "hourly": "temperature_2m", "models": "icon_seamless"})
    ens_data = ens.pobierz_wiazki_bezpiecznie(PUNKTY, MIASTA, MIASTA_WYKRES)
    nwp_ecmwf = [dzienne_extrema_nwp(x) for x in raw_ecmwf]
    nwp_gfs   = [dzienne_extrema_nwp(x) for x in raw_gfs]
    nwp_icon  = [dzienne_extrema_nwp(x) for x in raw_icon]

    bazowe_cechy = []
    doy_today = min(dzis.dayofyear, 365)
    d0, d1 = dzis, dzis - pd.Timedelta(days=1)

    for idx, (lat, lon) in enumerate(PUNKTY):
        item = raw_obs[idx]
        elev = float(item.get("elevation", 0.0))
        h = pd.DataFrame(item["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h.set_index("time")

        rad = np.deg2rad(h["wind_direction_10m"])
        h["wind_u"] = -h["wind_speed_10m"] * np.sin(rad)
        h["wind_v"] = -h["wind_speed_10m"] * np.cos(rad)
        h["snow_depth"] = h["snow_depth"].fillna(0.0)

        d = h.resample("D").agg(
            temp_mean=("temperature_2m", "mean"),
            temp_max=("temperature_2m", "max"),
            temp_min=("temperature_2m", "min"),
            humidity_mean=("relative_humidity_2m", "mean"),
            dew_point_mean=("dew_point_2m", "mean"),
            pressure_mean=("pressure_msl", "mean"),
            cloud_mean=("cloud_cover", "mean"),
            wind_u=("wind_u", "mean"),
            wind_v=("wind_v", "mean"),
            wind_speed_mean=("wind_speed_10m", "mean"),
            snow_depth_mean=("snow_depth", "mean"),
        )

        tmean0 = float(d.loc[d0, "temp_mean"])
        tmax0  = float(d.loc[d0, "temp_max"])
        tmin0  = float(d.loc[d0, "temp_min"])
        dew0   = float(d.loc[d0, "dew_point_mean"])

        bazowe_cechy.append({
            "lat": lat, "lon": lon, "elevation": elev,
            "temp_max": tmax0, "temp_min": tmin0, "temp_amp": tmax0 - tmin0,
            "dew_dep_tmax": tmax0 - dew0,
            "dew_dep_tmin": tmean0 - dew0,
            "pressure_mean": float(d.loc[d0, "pressure_mean"]),
            "pressure_diff_24h": float(d.loc[d0, "pressure_mean"] - d.loc[d1, "pressure_mean"]),
            "humidity_mean": float(d.loc[d0, "humidity_mean"]),
            "cloud_mean": float(d.loc[d0, "cloud_mean"]),
            "wind_u": float(d.loc[d0, "wind_u"]),
            "wind_v": float(d.loc[d0, "wind_v"]),
            "wind_speed_mean": float(d.loc[d0, "wind_speed_mean"]),
            "snow_depth_mean": float(d.loc[d0, "snow_depth_mean"]),
            "doy_sin": np.sin(2 * np.pi * doy_today / 365.0),
            "doy_cos": np.cos(2 * np.pi * doy_today / 365.0),
        })

    shp_path = shpreader.natural_earth(resolution="10m", category="cultural", name="admin_0_countries")
    poland_geom = next(
        rec.geometry for rec in shpreader.Reader(shp_path).records()
        if rec.attributes.get("ADM0_A3") == "POL" or rec.attributes.get("NAME") == "Poland"
    )

    grid_lon = np.linspace(14.0, 24.3, 240)
    grid_lat = np.linspace(48.9, 55.0, 240)
    LON, LAT = np.meshgrid(grid_lon, grid_lat)
    maska_pl = shapely.contains_xy(poland_geom, LON, LAT)

    def styl_tla(ax):
        ax.set_extent([13.8, 24.4, 48.8, 55.1], crs=ccrs.PlateCarree())
        ax.set_facecolor("#dbeafe")
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#e5e7eb", zorder=0)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="#6b7280", linewidth=0.8, zorder=4)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#4b5563", linewidth=0.8, zorder=4)
        ax.add_geometries([poland_geom], crs=ccrs.PlateCarree(), facecolor="none", edgecolor="#111827", linewidth=1.5, zorder=5)

    proj = ccrs.LambertConformal(central_longitude=19.2, central_latitude=52.0)
    halo = [pe.withStroke(linewidth=2.6, foreground="white")]

    meta_json = {"updated_at": czas_str, "horizons": {}, "cities": {}}
    hist_rows = []
    tryby = [
        {
            "key": "tmax",
            "nwp_idx": 0,
            "baza_fn": baza_tmax,
            "dew_col": "dew_dep_tmax",
            "today_col": "temp_max",
            "title_short": "Tmax (dzień)",
            "cbar_label": "Prognozowana temperatura maksymalna w dzień — Tmax [°C]",
            "cbar_board": "Prognozowana temperatura maksymalna w dzień — Tmax (kalibracja IMGW)",
        },
        {
            "key": "tmin",
            "nwp_idx": 1,
            "baza_fn": baza_tmin,
            "dew_col": "dew_dep_tmin",
            "today_col": "temp_min",
            "title_short": "Tmin (noc)",
            "cbar_label": "Prognozowana temperatura minimalna w nocy — Tmin [°C]",
            "cbar_board": "Prognozowana temperatura minimalna w nocy — Tmin (kalibracja IMGW)",
        },
    ]

    dni_lista = [24, 48, 72, 96, 120, 144, 168]

    for cfg in tryby:
        key = cfg["key"]
        idx_nwp = cfg["nwp_idx"]
        dane_map = {}

        for lead_days in range(1, 8):
            h = lead_days * 24
            target_date = dzis + pd.Timedelta(days=lead_days)
            df_g = pd.DataFrame(bazowe_cechy)
            df_g["dew_depression"] = df_g[cfg["dew_col"]]

            booster = lgb.Booster(model_file=f"models/lgbm_hybrid_imgw_{key}_{h}h.txt")
            feat_names = booster.feature_name()
            use_icon = any(f.startswith("icon_") for f in feat_names)

            df_g["expected_base_target"] = [
                cfg["baza_fn"](r["lat"], r["lon"], r["elevation"], target_date) for _, r in df_g.iterrows()
            ]
            df_g[f"ecmwf_{key}"] = [float(s[idx_nwp].get(target_date, np.nan)) for s in nwp_ecmwf]
            df_g[f"gfs_{key}"]   = [float(s[idx_nwp].get(target_date, np.nan)) for s in nwp_gfs]

            if use_icon:
                df_g[f"icon_{key}"] = [float(s[idx_nwp].get(target_date, np.nan)) for s in nwp_icon]
                nwp_cols = [f"ecmwf_{key}", f"gfs_{key}", f"icon_{key}"]
                df_g["icon_minus_ecmwf"] = df_g[f"icon_{key}"] - df_g[f"ecmwf_{key}"]
            else:
                nwp_cols = [f"ecmwf_{key}", f"gfs_{key}"]
                
            ens_grid = ens.filtruj_nwp_wiazkami(df_g, key, target_date, lead_days, ens_data, use_icon)
            df_g["nwp_mean"]        = df_g[nwp_cols].mean(axis=1)
            df_g["nwp_std"]         = df_g[nwp_cols].std(axis=1)
            df_g["nwp_range"]       = df_g[nwp_cols].max(axis=1) - df_g[nwp_cols].min(axis=1)
            df_g["ecmwf_minus_gfs"] = df_g[f"ecmwf_{key}"] - df_g[f"gfs_{key}"]
            df_g["nwp_anom_mean"]   = df_g["nwp_mean"] - df_g["expected_base_target"]
            df_g["nwp_vs_today"]    = df_g["nwp_mean"] - df_g[cfg["today_col"]]

            df_g["pred_val"] = df_g["nwp_mean"] + booster.predict(df_g[feat_names].astype(float))
            w_ens = {5: 0.35, 6: 0.55, 7: 0.70}.get(lead_days, 0.0)
            if w_ens > 0.0 and ens_grid is not None and "med" in ens_grid:
                med = np.asarray(ens_grid["med"], dtype=float)
                pred_ml = df_g["pred_val"].to_numpy(dtype=float)
                df_g["pred_val"] = np.where(np.isfinite(med), (1.0 - w_ens) * pred_ml + w_ens * med, pred_ml)
                shift = float(np.nanmean(df_g["pred_val"].to_numpy(dtype=float) - pred_ml))
                print(f"  [Blend wiązek] D+{lead_days} {key.upper()}: waga ens_med={int(w_ens*100)}%, korekta śr. {shift:+.2f}°C")

            pts = np.column_stack([df_g["lon"].values, df_g["lat"].values])
            Z_t = np.where(maska_pl, griddata(pts, df_g["pred_val"].values, (LON, LAT), method="cubic"), np.nan)
            Z_r = np.where(maska_pl, np.clip(griddata(pts, df_g["nwp_range"].values, (LON, LAT), method="cubic"), 0, None), np.nan)

            m_vals = {
                m: {
                    "temp":  round(float(griddata(pts, df_g["pred_val"].values,  (mlo, mla), method="cubic")), 1),
                    "range": round(float(griddata(pts, df_g["nwp_range"].values, (mlo, mla), method="cubic")), 1),
                }
                for m, (mla, mlo, *_) in MIASTA.items()
            }
            ens.dopisz_wiersze_historii(hist_rows, dzis, target_date, lead_days, key, MIASTA, pts, df_g, m_vals, ens_grid, use_icon)
            dane_map[h] = {"date": target_date, "Z_t": Z_t, "Z_r": Z_r, "miasta": m_vals, "df": df_g, "use_icon": use_icon}

            h_slot = meta_json["horizons"].setdefault(str(h), {"date": target_date.strftime("%d.%m.%Y")})
            h_slot[key] = {
                "min": round(float(np.nanmin(Z_t)), 1),
                "max": round(float(np.nanmax(Z_t)), 1),
                "avg_spread": round(float(df_g["nwp_range"].mean()), 1),
            }
            for m, v in m_vals.items():
                c_slot = meta_json["cities"].setdefault(m, {}).setdefault(str(h), {})
                c_slot[key] = v["temp"]
                c_slot[f"{key}_range"] = v["range"]

            # Mapa pojedyncza 2-panelowa dla danego dnia
            vmin, vmax = int(np.floor(np.nanmin(Z_t))), int(np.ceil(np.nanmax(Z_t)))
            if vmax - vmin < 4:
                vmin -= 1; vmax += 1
            cmap_h = wytnij_palete(vmin, vmax)

            fig, axes = plt.subplots(1, 2, figsize=(16, 8.0), subplot_kw={"projection": proj}, facecolor="#f8fafc")
            ax1, ax2 = axes
            styl_tla(ax1); styl_tla(ax2)

            cf1 = ax1.contourf(LON, LAT, Z_t, levels=np.linspace(vmin, vmax, 33), cmap=cmap_h, transform=ccrs.PlateCarree(), extend="both", zorder=2)
            ax1.contour(LON, LAT, Z_t, levels=np.arange(vmin, vmax + 1, 1), colors="#0f172a", linewidths=0.45, alpha=0.35, transform=ccrs.PlateCarree(), zorder=3)
            if vmin < 0 < vmax:
                ax1.contour(LON, LAT, Z_t, levels=[0.0], colors="#0f172a", linewidths=1.4, linestyles="--", transform=ccrs.PlateCarree(), zorder=3)

            for m, (mla, mlo, dx, dy, ha, va) in MIASTA.items():
                ax1.plot(mlo, mla, "o", color="#0f172a", markersize=4.5, markeredgecolor="white", markeredgewidth=1.0, transform=ccrs.PlateCarree(), zorder=6)
                ax1.text(mlo + dx, mla + dy, f"{m}\n{m_vals[m]['temp']:.1f}°C", fontsize=8.5, fontweight="bold", color="#0f172a", ha=ha, va=va, path_effects=halo, transform=ccrs.PlateCarree(), zorder=7)

            ticks_t = np.arange(vmin, vmax + 1, 1 if (vmax - vmin) <= 12 else 2)
            cb1 = plt.colorbar(cf1, ax=ax1, orientation="horizontal", pad=0.04, fraction=0.048, aspect=30, ticks=ticks_t)
            cb1.ax.set_xticklabels([f"{int(t)}°" for t in ticks_t], fontsize=9.5, fontweight="bold")
            cb1.set_label(cfg["cbar_label"], fontsize=10, fontweight="bold")
            modele_tag = "ECMWF/GFS/ICON" if use_icon else "ECMWF/GFS"
            ax1.set_title(f"Prognoza {cfg['title_short']} (D+{lead_days} / +{h}h) | IMGW\nData docelowa: {target_date.strftime('%d.%m.%Y')}", fontsize=12, fontweight="bold", pad=12)

            rmax = int(np.ceil(max(2.0, float(np.nanmax(Z_r)))))
            cf2 = ax2.contourf(LON, LAT, Z_r, levels=np.linspace(0, rmax, 25), cmap="YlOrRd", transform=ccrs.PlateCarree(), extend="max", zorder=2)
            for m, (mla, mlo, dx, dy, ha, va) in MIASTA.items():
                ax2.plot(mlo, mla, "o", color="#0f172a", markersize=3.5, markeredgecolor="white", markeredgewidth=0.8, transform=ccrs.PlateCarree(), zorder=6)
                ax2.text(mlo + dx, mla + dy, f"±{m_vals[m]['range']/2:.1f}°", fontsize=8, fontweight="bold", color="#0f172a", ha=ha, va=va, path_effects=halo, transform=ccrs.PlateCarree(), zorder=7)

            ticks_r = np.arange(0, rmax + 1, 1 if rmax <= 8 else 2)
            cb2 = plt.colorbar(cf2, ax=ax2, orientation="horizontal", pad=0.04, fraction=0.048, aspect=30, ticks=ticks_r)
            cb2.ax.set_xticklabels([f"{int(r)}°" for r in ticks_r], fontsize=9.5, fontweight="bold")
            cb2.set_label(f"Rozstęp {key.upper()} między {modele_tag} [°C]", fontsize=10, fontweight="bold")
            ax2.set_title(f"Niepewność modeli NWP (+{h}h)\nŚr. rozstęp w kraju: {df_g['nwp_range'].mean():.1f} °C", fontsize=12, fontweight="bold", pad=12)

            fig.suptitle(f"System Hybrydowy {cfg['title_short']} (IMGW)  |  D+{lead_days} (+{h}h)  |  {czas_str}", fontsize=14, fontweight="bold", y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.94])
            plt.savefig(MAPS_DIR / f"mapa_{key}_{h}h.png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)

        # Plansza 3-dniowa (D+1 .. D+3)
        min3 = int(np.floor(min(np.nanmin(dane_map[h]["Z_t"]) for h in [24, 48, 72])))
        max3 = int(np.ceil(max(np.nanmax(dane_map[h]["Z_t"]) for h in [24, 48, 72])))
        if max3 - min3 < 4:
            min3 -= 1; max3 += 1
        cmap_3d = wytnij_palete(min3, max3)

        fig3, axes3 = plt.subplots(1, 3, figsize=(19.5, 7.2), subplot_kw={"projection": proj}, facecolor="#f8fafc")
        etykiety_3d = {24: "Jutro (+24h)", 48: "Pojutrze (+48h)", 72: "Za 3 dni (+72h)"}
        for ax, h in zip(axes3, [24, 48, 72]):
            styl_tla(ax)
            Z_t = dane_map[h]["Z_t"]
            d_str = dane_map[h]["date"].strftime("%d.%m.%Y")
            sr_r = dane_map[h]["df"]["nwp_range"].mean()
            cf = ax.contourf(LON, LAT, Z_t, levels=np.linspace(min3, max3, 33), cmap=cmap_3d, transform=ccrs.PlateCarree(), extend="both", zorder=2)
            ax.contour(LON, LAT, Z_t, levels=np.arange(min3, max3 + 1, 1), colors="#0f172a", linewidths=0.4, alpha=0.35, transform=ccrs.PlateCarree(), zorder=3)
            if min3 < 0 < max3:
                ax.contour(LON, LAT, Z_t, levels=[0.0], colors="#0f172a", linewidths=1.3, linestyles="--", transform=ccrs.PlateCarree(), zorder=3)
            for m, (mla, mlo, dx, dy, ha, va) in MIASTA.items():
                val = dane_map[h]["miasta"][m]["temp"]
                ax.plot(mlo, mla, "o", color="#0f172a", markersize=3.8, markeredgecolor="white", markeredgewidth=0.9, transform=ccrs.PlateCarree(), zorder=6)
                ax.text(mlo + dx, mla + dy, f"{m}\n{val:.1f}°", fontsize=7.5, fontweight="bold", color="#0f172a", ha=ha, va=va, path_effects=halo, transform=ccrs.PlateCarree(), zorder=7)
            ax.set_title(f"{etykiety_3d[h]} — {d_str}\nŚr. rozbieżność NWP: ±{sr_r/2:.1f} °C", fontsize=11.5, fontweight="bold", pad=10)

        ticks_3d = np.arange(min3, max3 + 1, 1 if (max3 - min3) <= 14 else 2)
        cbar_ax3 = fig3.add_axes([0.22, 0.07, 0.56, 0.032])
        cb3 = fig3.colorbar(cf, cax=cbar_ax3, orientation="horizontal", ticks=ticks_3d)
        cb3.ax.set_xticklabels([f"{int(t)}°C" for t in ticks_3d], fontsize=10, fontweight="bold")
        cb3.set_label(cfg["cbar_board"], fontsize=10.5, fontweight="bold")
        fig3.suptitle(f"Prognoza Hybrydowa {cfg['title_short']} na 3 dni (IMGW + ECMWF/GFS/ICON)  |  {czas_str}", fontsize=15, fontweight="bold", y=0.96)
        plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.14, wspace=0.05)
        plt.savefig(MAPS_DIR / f"mapa_{key}_3dni.png", dpi=160, bbox_inches="tight", facecolor=fig3.get_facecolor())
        plt.close(fig3)

        # Plansza 7-dniowa (2x4: 7 map + wykres trendu w 8. panelu)
        min7 = int(np.floor(min(np.nanmin(dane_map[h]["Z_t"]) for h in dni_lista)))
        max7 = int(np.ceil(max(np.nanmax(dane_map[h]["Z_t"]) for h in dni_lista)))
        if max7 - min7 < 4:
            min7 -= 1; max7 += 1
        cmap_7d = wytnij_palete(min7, max7)

        fig7 = plt.figure(figsize=(21, 11.4), facecolor="#f8fafc")
        cf7 = None
        for idx_d, h in enumerate(dni_lista, start=1):
            ax = fig7.add_subplot(2, 4, idx_d, projection=proj)
            styl_tla(ax)
            Z_t = dane_map[h]["Z_t"]
            d_str = dane_map[h]["date"].strftime("%d.%m")
            sr_r = dane_map[h]["df"]["nwp_range"].mean()
            tag_eg = " [E+G]" if not dane_map[h]["use_icon"] else ""

            cf7 = ax.contourf(LON, LAT, Z_t, levels=np.linspace(min7, max7, 33), cmap=cmap_7d, transform=ccrs.PlateCarree(), extend="both", zorder=2)
            ax.contour(LON, LAT, Z_t, levels=np.arange(min7, max7 + 1, 2), colors="#0f172a", linewidths=0.35, alpha=0.35, transform=ccrs.PlateCarree(), zorder=3)
            if min7 < 0 < max7:
                ax.contour(LON, LAT, Z_t, levels=[0.0], colors="#0f172a", linewidths=1.2, linestyles="--", transform=ccrs.PlateCarree(), zorder=3)

            for m, (mla, mlo, dx, dy, ha, va) in MIASTA.items():
                val = dane_map[h]["miasta"][m]["temp"]
                ax.plot(mlo, mla, "o", color="#0f172a", markersize=3.0, markeredgecolor="white", markeredgewidth=0.7, transform=ccrs.PlateCarree(), zorder=6)
                ax.text(mlo + dx, mla + dy, f"{val:.0f}°", fontsize=7.5, fontweight="bold", color="#0f172a", ha=ha, va=va, path_effects=halo, transform=ccrs.PlateCarree(), zorder=7)

            ax.set_title(f"D+{idx_d} ({d_str}){tag_eg}  |  NWP ±{sr_r/2:.1f}°", fontsize=10.5, fontweight="bold", pad=6)

        # 8. panel: wykres 7-dniowy dla wybranych miast
        ax_tr = fig7.add_subplot(2, 4, 8)
        ax_tr.set_facecolor("#ffffff")
        x_days = np.arange(1, 8)
        x_labels = [dane_map[h]["date"].strftime("%d.%m") for h in dni_lista]
        for m in MIASTA_WYKRES:
            y_vals = [dane_map[h]["miasta"][m]["temp"] for h in dni_lista]
            ax_tr.plot(x_days, y_vals, "o-", linewidth=2.2, markersize=5, label=m, color=KOLORY_WYKRES[m])
        ax_tr.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.6)
        ax_tr.set_title(f"Przebieg 7-dniowy — {cfg['title_short']}", fontsize=10.5, fontweight="bold", pad=6)
        ax_tr.set_xticks(x_days)
        ax_tr.set_xticklabels(x_labels, fontsize=8.5, rotation=25)
        ax_tr.set_ylabel("Temperatura [°C]", fontsize=9, fontweight="bold")
        ax_tr.grid(True, linestyle="--", alpha=0.35)
        ax_tr.legend(fontsize=8, frameon=True, loc="best")

        ticks_7d = np.arange(min7, max7 + 1, 1 if (max7 - min7) <= 16 else 2)
        cbar_ax7 = fig7.add_axes([0.22, 0.045, 0.56, 0.024])
        cb7 = fig7.colorbar(cf7, cax=cbar_ax7, orientation="horizontal", ticks=ticks_7d)
        cb7.ax.set_xticklabels([f"{int(t)}°C" for t in ticks_7d], fontsize=9.5, fontweight="bold")
        cb7.set_label(cfg["cbar_board"], fontsize=10.5, fontweight="bold")

        fig7.suptitle(f"Prognoza Hybrydowa {cfg['title_short']} na 7 dni (IMGW + ECMWF/GFS/ICON)  |  {czas_str}", fontsize=16, fontweight="bold", y=0.975)
        plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.10, wspace=0.10, hspace=0.18)
        plt.savefig(MAPS_DIR / f"mapa_{key}_7dni.png", dpi=150, bbox_inches="tight", facecolor=fig7.get_facecolor())
        plt.close(fig7)

        print(f"Wygenerowano komplet 9 map (7 dni + plansze 3d i 7d) dla {key.upper()}.")

    with open(DOCS_DIR / "latest.json", "w", encoding="utf-8") as f:
        json.dump(meta_json, f, ensure_ascii=False, indent=2)
    print("Zapisano wszystkie 18 map (Tmax + Tmin, 7 dni) oraz docs/latest.json.")
    ens.zapisz_historie_i_wykres_14d(hist_rows, dzis, ens_data, MAPS_DIR, czas_str)

    # Wysyłka obu plansz 7-dniowych na wszystkie skonfigurowane Discordy
    webhook_urls = []
    for var_name in ("DISCORD_WEBHOOK_URL", "DISCORD_WEBHOOK_URL_2"):
        raw_val = os.environ.get(var_name, "")
        for u in raw_val.replace("\n", ",").split(","):
            if u.strip():
                webhook_urls.append(u.strip())

    if webhook_urls:
        linie_day, linie_night = [], []
        for idx_d, h in enumerate(dni_lista, start=1):
            info = meta_json["horizons"][str(h)]
            d_short = info["date"][:5]
            linie_day.append(
                f"• **D+{idx_d} ({d_short}):** `{info['tmax']['min']:+.1f}° .. {info['tmax']['max']:+.1f}°C`  (NWP ±{info['tmax']['avg_spread']/2:.1f}°)"
            )
            linie_night.append(
                f"• **D+{idx_d} ({d_short}):** `{info['tmin']['min']:+.1f}° .. {info['tmin']['max']:+.1f}°C`  (NWP ±{info['tmin']['avg_spread']/2:.1f}°)"
            )

        min_night = min(meta_json["horizons"][str(h)]["tmin"]["min"] for h in dni_lista)
        max_day   = max(meta_json["horizons"][str(h)]["tmax"]["max"] for h in dni_lista)

        alerty = []
        if min_night <= -10.0:
            alerty.append(f"🥶 Silny mróz nocą w nadchodzącym tygodniu (do **{min_night:.1f} °C**)")
        elif min_night <= 0.0:
            alerty.append(f"❄️ Nocne przymrozki/mróz w ciągu 7 dni (lokalnie do **{min_night:.1f} °C**)")
        if max_day >= 30.0:
            alerty.append(f"🔥 Fala upałów w ciągu 7 dni (lokalnie do **{max_day:.1f} °C**)")

        naglowek = "\n".join(alerty) + "\n\n" if alerty else ""
        pages_url = os.environ.get("PAGES_URL", "").strip()
        link_str = f"\n\n🌐 **Interaktywny panel (7 dni, Tmax/Tmin):** {pages_url}" if pages_url else ""

        payload = {
            "username": "Boreash ML",
            "embeds": [
                {
                    "title": f"☀️ Boreash ML — Dzień (Tmax) 7 dni | {czas_str}",
                    "description": naglowek + "\n".join(linie_day) + link_str,
                    "color": 0xF97316,
                    "image": {"url": "attachment://mapa_tmax_7dni.png"},
                },
                {
                    "title": f"🌙 Boreash ML — Noc (Tmin) 7 dni | {czas_str}",
                    "description": "\n".join(linie_night),
                    "color": 0x3B82F6,
                    "image": {"url": "attachment://mapa_tmin_7dni.png"},
                    "footer": {"text": "Boreash ML | LightGBM MOS (IMGW) + ECMWF / GFS / ICON"},
                },
            ],
        }

        for i, url in enumerate(webhook_urls, start=1):
            try:
                with open(MAPS_DIR / "mapa_tmax_7dni.png", "rb") as f1, open(MAPS_DIR / "mapa_tmin_7dni.png", "rb") as f2:
                    resp = requests.post(
                        url,
                        data={"payload_json": json.dumps(payload)},
                        files=[
                            ("files[0]", ("mapa_tmax_7dni.png", f1, "image/png")),
                            ("files[1]", ("mapa_tmin_7dni.png", f2, "image/png")),
                        ],
                        timeout=30,
                    )
                print(f"Status wysyłki na Discorda #{i}:", resp.status_code)
                if resp.status_code not in (200, 204):
                    print(resp.text[:300])
            except Exception as e:
                print(f"Błąd wysyłki na Discorda #{i}:", e)
    else:
        print("Pominięto Discorda (brak zmiennych DISCORD_WEBHOOK_URL).")


if __name__ == "__main__":
    main()
