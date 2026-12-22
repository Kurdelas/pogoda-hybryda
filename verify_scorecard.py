import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import meteostat as ms
import numpy as np
import pandas as pd
import requests

HIST_PATH = Path("history/forecasts.csv")
BUFOR_DNI = 2  # Pomija wczorajsze wstępne odczyty Meteostatu (pełne depesze spływają po ~2 dniach)

STACJE_WMO = {
    "Gdańsk":    "12155",
    "Szczecin":  "12205",
    "Olsztyn":   "12272",
    "Białystok": "12295",
    "Poznań":    "12330",
    "Warszawa":  "12375",
    "Wrocław":   "12424",
    "Lublin":    "12495",
    "Katowice":  "12560",
    "Kraków":    "12566",
    "Rzeszów":   "12580",
    "Zakopane":  "12625",
}


def pobierz_obserwacje(start_date, end_date):
    rekordy = []
    for miasto, wmo_id in STACJE_WMO.items():
        try:
            if hasattr(ms, "daily"):
                ts = ms.daily(ms.Station(id=wmo_id), start_date, end_date)
                df_obs = ts.fetch()
            else:
                from meteostat import Daily
                df_obs = Daily(
                    wmo_id,
                    datetime(start_date.year, start_date.month, start_date.day),
                    datetime(end_date.year, end_date.month, end_date.day),
                ).fetch()

            if df_obs is None or df_obs.empty:
                continue
            if isinstance(df_obs.index, pd.MultiIndex):
                df_obs = df_obs.droplevel(0)

            for dt_idx, row in df_obs.iterrows():
                d_str = pd.Timestamp(dt_idx).strftime("%Y-%m-%d")
                if "tmax" in row and pd.notna(row["tmax"]):
                    rekordy.append({"target_date": d_str, "city": miasto, "metric": "tmax", "obs": float(row["tmax"])})
                if "tmin" in row and pd.notna(row["tmin"]):
                    rekordy.append({"target_date": d_str, "city": miasto, "metric": "tmin", "obs": float(row["tmin"])})
        except Exception as e:
            print(f"Brak obserwacji dla {miasto} ({wmo_id}): {e}")
    return pd.DataFrame(rekordy)


def _mae(sub, col):
    if col not in sub.columns:
        return np.nan
    s = pd.to_numeric(sub[col], errors="coerce")
    valid = s.notna()
    if not valid.any():
        return np.nan
    return float((s[valid] - sub.loc[valid, "obs"]).abs().mean())


def _bias_num(sub, col):
    if col not in sub.columns:
        return np.nan
    s = pd.to_numeric(sub[col], errors="coerce")
    valid = s.notna()
    if not valid.any():
        return np.nan
    return float((s[valid] - sub.loc[valid, "obs"]).mean())


def _bias_str(sub, col):
    val = _bias_num(sub, col)
    return f"{val:+6.2f}" if np.isfinite(val) else "   -  "


def zbuduj_tabele(df_m):
    linie = [
        "D  | Bor | ECM | GFS | ICO | Bias | Zysk |  N",
        "---+-----+-----+-----+-----+------+------+---",
    ]
    for lead in range(1, 8):
        sub = df_m[df_m["lead_days"] == lead]
        if sub.empty:
            continue
        mae_b = _mae(sub, "boreash")
        bias_b = _bias_num(sub, "boreash")
        mae_e = _mae(sub, "ecmwf")
        mae_g = _mae(sub, "gfs")
        mae_i = _mae(sub, "icon")

        surowe = [x for x in (mae_e, mae_g, mae_i) if np.isfinite(x)]
        best_raw = min(surowe) if surowe else np.nan
        diff = mae_b - best_raw if np.isfinite(best_raw) else np.nan

        f_e = f"{mae_e:5.2f}" if np.isfinite(mae_e) else "  -  "
        f_g = f"{mae_g:5.2f}" if np.isfinite(mae_g) else "  -  "
        f_i = f"{mae_i:5.2f}" if np.isfinite(mae_i) else "  -  "
        if np.isfinite(diff):
            ikona = " ✅" if diff <= 0.0 else " ⚠️"
            f_z = f"{diff:+6.2f}"
        else:
            ikona = ""
            f_z = "   -  "

        linie.append(
            f"D+{lead}|{mae_b:5.2f}|{f_e}|{f_g}|{f_i}|{bias_b:+6.2f}|{f_z}|{len(sub):3d}{ikona}"
        )
    return "\n".join(linie)


def zbuduj_diagnostyke(df_m):
    linie = [
        "Bias  | Bor  | ECM  | GFS  | ICO",
        "------+------+------+------+------",
    ]
    for nazwa, l_min, l_max in [("D+1-3", 1, 3), ("D+5-7", 5, 7)]:
        sub = df_m[(df_m["lead_days"] >= l_min) & (df_m["lead_days"] <= l_max)]
        if sub.empty:
            continue
        linie.append(
            f"{nazwa:5s} |{_bias_str(sub, 'boreash')}|{_bias_str(sub, 'ecmwf')}|{_bias_str(sub, 'gfs')}|{_bias_str(sub, 'icon')}"
        )

    d57 = df_m[df_m["lead_days"] >= 5]
    extra = []
    if not d57.empty:
        # Porównanie przed/po filtrze wiązek, jeśli kolumny raw/filt istnieją w CSV
        for base, etyk in [("ecmwf", "ECM"), ("gfs", "GFS"), ("icon", "ICO"), ("boreash", "Bor")]:
            kand_raw = [c for c in (f"{base}_raw", f"{base}_surowy", f"{base}_before") if c in d57.columns]
            kand_flt = [c for c in (f"{base}_filt", f"{base}_filtered", f"{base}_after", base) if c in d57.columns]
            if kand_raw and kand_flt and kand_raw[0] != kand_flt[0]:
                c_raw, c_flt = kand_raw[0], kand_flt[0]
                m_raw, m_flt = _mae(d57, c_raw), _mae(d57, c_flt)
                b_raw, b_flt = _bias_num(d57, c_raw), _bias_num(d57, c_flt)
                if np.isfinite(m_raw) and np.isfinite(m_flt):
                    dm = m_flt - m_raw
                    ik = "✅" if dm <= 0.0 else "⚠️"
                    extra.append(
                        f"{etyk}: MAE {m_raw:.2f}->{m_flt:.2f} ({dm:+.2f}{ik}) B {b_raw:+.1f}->{b_flt:+.1f}"
                    )

        # Statystyki samej mediany/średniej wiązek, jeśli zapisane w CSV
        for col in d57.columns:
            cl = col.lower()
            if any(k in cl for k in ("ens_med", "ens_p50", "ens_q50", "ens_mean", "wiazki_med", "wiazka_med", "wiazki_p50", "ens_center")):
                if any(bad in cl for bad in ("std", "spread", "iqr", "p10", "p90", "shift", "diff", "corr", "flag")):
                    continue
                m_ens = _mae(d57, col)
                b_ens = _bias_num(d57, col)
                if np.isfinite(m_ens):
                    extra.append(f"Wiązki ({col[:10]}): MAE {m_ens:.2f} | B {b_ens:+.2f}")

        # Bezpośrednia korekta/przesunięcie filtra, jeśli zapisane w CSV
        for col in d57.columns:
            cl = col.lower()
            if any(k in cl for k in ("filter_shift", "ens_shift", "korekta", "delta_filt", "clip")):
                vals = pd.to_numeric(d57[col], errors="coerce")
                if vals.notna().sum() >= 5:
                    extra.append(f"Filtr ({col[:12]}): śr. {vals.mean():+.2f} °C")

    if extra:
        linie.append("")
        linie.append("Filtr wiązek (D+5..7):")
        linie.extend(extra)

    return "\n".join(linie)


def wyslij(webhook_url, embeds):
    payload = {"username": "Boreash ML — Scorecard", "embeds": embeds}
    r = requests.post(webhook_url, json=payload, timeout=30)
    print("Status wysyłki Scorecarda:", r.status_code)
    if r.status_code not in (200, 204):
        print(r.text[:300])


def main():
    webhook = os.environ.get("DISCORD_ADMIN_WEBHOOK", "").strip()
    if not webhook:
        print("Brak DISCORD_ADMIN_WEBHOOK — pomijam wysyłkę scorecarda.")
        return

    teraz_pl = datetime.now(ZoneInfo("Europe/Warsaw"))
    czas_str = teraz_pl.strftime("%d.%m.%Y %H:%M")

    if os.environ.get("GITHUB_EVENT_NAME") == "schedule" and teraz_pl.hour >= 14:
        print("Wieczorny cron — scorecard wysyłany jest tylko rano.")
        return

    if not HIST_PATH.exists():
        print("Brak pliku history/forecasts.csv — najpierw uruchom run_forecast.py.")
        return

    df = pd.read_csv(HIST_PATH)
    for col in ("boreash", "ecmwf", "gfs", "icon", "lead_days"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    koniec_okna = teraz_pl.date() - timedelta(days=BUFOR_DNI)
    start_okna = koniec_okna - timedelta(days=30)

    df_eval = df[(df["target_date"] >= start_okna.isoformat()) & (df["target_date"] <= koniec_okna.isoformat())].copy()
    if df_eval.empty:
        wyslij(webhook, [{
            "title": f"📊 Boreash ML Scorecard — aktywowany ({czas_str})",
            "description": (
                f"Zapisano **`{len(df)}`** rekordów prognoz w `history/forecasts.csv`.\n"
                "Pierwsza tabela skuteczności pojawi się po zebraniu zweryfikowanych pomiarów."
            ),
            "color": 0x38BDF8,
        }])
        return

    min_d = datetime.strptime(df_eval["target_date"].min(), "%Y-%m-%d").date()
    max_d = datetime.strptime(df_eval["target_date"].max(), "%Y-%m-%d").date()
    df_obs = pobierz_obserwacje(min_d, max_d)

    if df_obs.empty:
        wyslij(webhook, [{
            "title": f"📊 Boreash ML Scorecard — oczekiwanie na pomiary ({czas_str})",
            "description": (
                f"W archiwum jest **`{len(df)}`** rekordów, ale stacje synoptyczne nie opublikowały jeszcze "
                f"dobowych odczytów za `{min_d} .. {max_d}`."
            ),
            "color": 0x94A3B8,
        }])
        return

    merged = df_eval.merge(df_obs, on=["target_date", "city", "metric"], how="inner")
    if merged.empty:
        print("Brak wspólnych dat między prognozami a obserwacjami.")
        return

    ostatni_dzien = merged["target_date"].max()
    zakres = f"{merged['target_date'].min()} .. {ostatni_dzien}"
    embeds = []

    for metric, tytul, kolor in [
        ("tmax", f"☀️ Scorecard Tmax (dzień) — MAE [°C] | {zakres}", 0xF97316),
        ("tmin", f"🌙 Scorecard Tmin (noc) — MAE [°C] | {zakres}", 0x3B82F6),
    ]:
        sub_m = merged[merged["metric"] == metric]
        if sub_m.empty:
            continue
        tabela = zbuduj_tabele(sub_m)
        diag = zbuduj_diagnostyke(sub_m)

        ost = sub_m[(sub_m["target_date"] == ostatni_dzien) & (sub_m["lead_days"] == 1)]
        if not ost.empty:
            mae_ost = (ost["boreash"] - ost["obs"]).abs().mean()
            dopisek = f"\nNajnowszy zweryfikowany D+1 (`{ostatni_dzien}`): **MAE {mae_ost:.2f} °C** ({len(ost)} stacji)"
        else:
            dopisek = ""

        embeds.append({
            "title": tytul,
            "description": f"```text\n{tabela}\n```\n```text\n{diag}\n```{dopisek}",
            "color": kolor,
            "footer": {
                "text": f"Boreash ML Private | bufor {BUFOR_DNI}d | Zysk = Bor minus najlepszy NWP | {czas_str}"
            },
        })

    if embeds:
        wyslij(webhook, embeds)


if __name__ == "__main__":
    main()
