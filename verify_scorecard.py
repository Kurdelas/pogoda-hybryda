import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import meteostat as ms
import numpy as np
import pandas as pd
import requests

HIST_PATH = Path("history/forecasts.csv")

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


def zbuduj_tabele(df_m):
    linie = [
        "Dzień | Boreash | ECMWF |  GFS  | ICON  | Bias  |  Zysk   |  N",
        "------+---------+-------+-------+-------+-------+---------+----",
    ]
    for lead in range(1, 8):
        sub = df_m[df_m["lead_days"] == lead]
        if sub.empty:
            continue
        mae_b = float((sub["boreash"] - sub["obs"]).abs().mean())
        bias_b = float((sub["boreash"] - sub["obs"]).mean())
        mae_e = float((sub["ecmwf"] - sub["obs"]).abs().mean()) if sub["ecmwf"].notna().any() else np.nan
        mae_g = float((sub["gfs"] - sub["obs"]).abs().mean()) if sub["gfs"].notna().any() else np.nan
        mae_i = float((sub["icon"] - sub["obs"]).abs().mean()) if sub["icon"].notna().any() else np.nan

        surowe = [x for x in (mae_e, mae_g, mae_i) if np.isfinite(x)]
        best_raw = min(surowe) if surowe else np.nan
        diff = mae_b - best_raw if np.isfinite(best_raw) else np.nan

        f_e = f"{mae_e:5.2f}" if np.isfinite(mae_e) else "  -  "
        f_g = f"{mae_g:5.2f}" if np.isfinite(mae_g) else "  -  "
        f_i = f"{mae_i:5.2f}" if np.isfinite(mae_i) else "  -  "
        if np.isfinite(diff):
            ikona = "✅" if diff <= 0.0 else "⚠️"
            f_z = f"{diff:+5.2f}{ikona}"
        else:
            f_z = "   -   "

        linie.append(f" D+{lead}  |  {mae_b:5.2f}  | {f_e} | {f_g} | {f_i} | {bias_b:+5.2f} | {f_z} | {len(sub):3d}")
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
    wczoraj = teraz_pl.date() - timedelta(days=1)
    start_okna = wczoraj - timedelta(days=30)

    df_eval = df[(df["target_date"] >= start_okna.isoformat()) & (df["target_date"] <= wczoraj.isoformat())].copy()
    if df_eval.empty:
        wyslij(webhook, [{
            "title": f"📊 Boreash ML Scorecard — aktywowany ({czas_str})",
            "description": (
                f"Zapisano **`{len(df)}`** rekordów prognoz w `history/forecasts.csv`.\n"
                "Pierwsza tabela skuteczności (MAE vs stacje IMGW) pojawi się za **2–3 dni**, "
                "gdy spłyną dobowe pomiary dla zapisanych dat."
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
                f"dobowych odczytów za `{min_d} .. {max_d}` (standardowe opóźnienie 1–2 dni)."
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

        ost = sub_m[(sub_m["target_date"] == ostatni_dzien) & (sub_m["lead_days"] == 1)]
        if not ost.empty:
            mae_ost = (ost["boreash"] - ost["obs"]).abs().mean()
            dopisek = f"\nNajnowszy zweryfikowany dzień D+1 (`{ostatni_dzien}`): **MAE {mae_ost:.2f} °C** ({len(ost)} stacji)"
        else:
            dopisek = ""

        embeds.append({
            "title": tytul,
            "description": f"```text\n{tabela}\n```{dopisek}",
            "color": kolor,
            "footer": {"text": f"Boreash ML Private Scorecard | Zysk = Boreash minus najlepszy pojedynczy NWP | {czas_str}"},
        })

    if embeds:
        wyslij(webhook, embeds)


if __name__ == "__main__":
    main()
