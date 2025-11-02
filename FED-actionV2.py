# ==============================================================
# Impact des décisions de taux d’intérêt sur les marchés actions
# Version avancée avec rendements anormaux, fenêtres variables et comparaison NASDAQ
# Auteur : [Votre Nom]
# Date : 2025
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
plt.style.use("seaborn-v0_8-darkgrid")

# ================== 1. Chargement des données ==================
# --- S&P 500 ---
sp500 = pd.read_csv("/Users/camilleauvity/Desktop/S&P 500 Historical Data.csv")
sp500["Price"] = pd.to_numeric(sp500["Price"].str.replace(",", ""), errors="coerce")
sp500["Return"] = sp500["Price"].pct_change()
sp500["Date"] = pd.to_datetime(sp500["Date"], format="%m/%d/%Y")
sp500.set_index("Date", inplace=True)
sp500.sort_index(inplace=True)

# --- NASDAQ Composite ---
nasdaq = pd.read_csv("/Users/camilleauvity/Desktop/NASDAQ Composite Historical Data.csv")
nasdaq["Price"] = pd.to_numeric(nasdaq["Price"].str.replace(",", ""), errors="coerce")
nasdaq["Return"] = nasdaq["Price"].pct_change()
nasdaq["Date"] = pd.to_datetime(nasdaq["Date"], format="%m/%d/%Y")
nasdaq.set_index("Date", inplace=True)
nasdaq.sort_index(inplace=True)

# --- Taux Fed ---
fed_rate = pd.read_csv("/Users/camilleauvity/Desktop/EFFR.csv", parse_dates=["observation_date"])
fed_rate.rename(columns={"observation_date": "Date", "EFFR": "FedRate"}, inplace=True)
fed_rate = fed_rate[(fed_rate["Date"] >= "2005-01-01") & (fed_rate["Date"] <= "2025-01-01")]

# --- Variation et type de taux ---
fed_rate["FedRateChange"] = fed_rate["FedRate"].diff()
def classify_change(x):
    if x > 0: return "Hike"
    elif x < 0: return "Cut"
    else: return "NoChange"
fed_rate["FedRateType"] = fed_rate["FedRateChange"].apply(classify_change)

# ================== 2. Dates des annonces FOMC ==================
fomc_dates = pd.to_datetime([
    "2008-09-16", "2015-12-16", "2018-12-19",
    "2020-01-28", "2022-03-16", "2023-07-26", "2024-09-18"
])
fomc = pd.DataFrame({"FOMC_Date": fomc_dates})
fomc = pd.merge(fomc, fed_rate[["Date", "FedRateType"]], left_on="FOMC_Date", right_on="Date", how="left")

# ================== 3. Étude d'événement ==================
window = 5  # jours avant/après
window_sizes = [20, 30, 60]  # Fenêtres pour le rendement attendu

# --- S&P 500 ---
sp500_all_events_list = {}
for window_size in window_sizes:
    event_returns = []
    for idx, row in fomc.iterrows():
        date = row["FOMC_Date"]
        type_event = row["FedRateType"]

        if date not in sp500.index:
            date = sp500.index[sp500.index.get_indexer([date], method="nearest")][0]

        start = date - timedelta(days=window*2)
        end = date + timedelta(days=window*2)
        window_data = sp500.loc[(sp500.index >= start) & (sp500.index <= end)].copy()

        # Rendement attendu : moyenne des `window_size` derniers jours avant annonce
        ref_start = date - timedelta(days=window_size + 10)
        ref_end = date - timedelta(days=1)
        expected_return = sp500.loc[(sp500.index >= ref_start) & (sp500.index <= ref_end)]["Return"].mean()

        window_data["DaysFromEvent"] = (window_data.index - date).days
        window_data["AbnormalReturn"] = window_data["Return"] - expected_return
        window_data["EventDate"] = date
        window_data["EventType"] = type_event
        event_returns.append(window_data[["DaysFromEvent", "Return", "AbnormalReturn", "EventType"]])

    sp500_all_events_list[f"window_{window_size}"] = pd.concat(event_returns)

# --- NASDAQ ---
nasdaq_all_events_list = {}
for window_size in window_sizes:
    event_returns = []
    for idx, row in fomc.iterrows():
        date = row["FOMC_Date"]
        type_event = row["FedRateType"]

        if date not in nasdaq.index:
            date = nasdaq.index[nasdaq.index.get_indexer([date], method="nearest")][0]

        start = date - timedelta(days=window*2)
        end = date + timedelta(days=window*2)
        window_data = nasdaq.loc[(nasdaq.index >= start) & (nasdaq.index <= end)].copy()

        # Rendement attendu : moyenne des `window_size` derniers jours avant annonce
        ref_start = date - timedelta(days=window_size + 10)
        ref_end = date - timedelta(days=1)
        expected_return = nasdaq.loc[(nasdaq.index >= ref_start) & (nasdaq.index <= ref_end)]["Return"].mean()

        window_data["DaysFromEvent"] = (window_data.index - date).days
        window_data["AbnormalReturn"] = window_data["Return"] - expected_return
        window_data["EventDate"] = date
        window_data["EventType"] = type_event
        event_returns.append(window_data[["DaysFromEvent", "Return", "AbnormalReturn", "EventType"]])

    nasdaq_all_events_list[f"window_{window_size}"] = pd.concat(event_returns)

# ================== 4. Rendements moyens ==================
# --- S&P 500 ---
sp500_mean_abnormal_by_window = {}
for window_size in window_sizes:
    mean_abnormal = sp500_all_events_list[f"window_{window_size}"].groupby("DaysFromEvent")["AbnormalReturn"].mean()
    cum_abnormal = (1 + mean_abnormal).cumprod() - 1
    sp500_mean_abnormal_by_window[f"window_{window_size}"] = cum_abnormal

# --- NASDAQ ---
nasdaq_mean_abnormal_by_window = {}
for window_size in window_sizes:
    mean_abnormal = nasdaq_all_events_list[f"window_{window_size}"].groupby("DaysFromEvent")["AbnormalReturn"].mean()
    cum_abnormal = (1 + mean_abnormal).cumprod() - 1
    nasdaq_mean_abnormal_by_window[f"window_{window_size}"] = cum_abnormal

# ================== 5. Visualisations ==================
# a) Comparaison des fenêtres pour le S&P 500
plt.figure(figsize=(12, 6))
for window_size in window_sizes:
    plt.plot(
        sp500_mean_abnormal_by_window[f"window_{window_size}"].index,
        sp500_mean_abnormal_by_window[f"window_{window_size}"]*100,
        marker="o",
        label=f"S&P 500 (Fenêtre {window_size} jours)"
    )
plt.axvline(0, color="red", linestyle="--", label="Jour annonce")
plt.title("Rendements anormaux cumulés pour le S&P 500 par fenêtre de référence")
plt.xlabel("Jours autour de l'événement")
plt.ylabel("Rendement cumulé anormal (%)")
plt.legend()
plt.show()

# b) Comparaison des fenêtres pour le NASDAQ
plt.figure(figsize=(12, 6))
for window_size in window_sizes:
    plt.plot(
        nasdaq_mean_abnormal_by_window[f"window_{window_size}"].index,
        nasdaq_mean_abnormal_by_window[f"window_{window_size}"]*100,
        marker="o",
        label=f"NASDAQ (Fenêtre {window_size} jours)"
    )
plt.axvline(0, color="red", linestyle="--", label="Jour annonce")
plt.title("Rendements anormaux cumulés pour le NASDAQ par fenêtre de référence")
plt.xlabel("Jours autour de l'événement")
plt.ylabel("Rendement cumulé anormal (%)")
plt.legend()
plt.show()

# c) Comparaison S&P 500 vs NASDAQ (fenêtre 30 jours)
plt.figure(figsize=(12, 6))
plt.plot(
    sp500_mean_abnormal_by_window["window_30"].index,
    sp500_mean_abnormal_by_window["window_30"]*100,
    marker="o",
    label="S&P 500"
)
plt.plot(
    nasdaq_mean_abnormal_by_window["window_30"].index,
    nasdaq_mean_abnormal_by_window["window_30"]*100,
    marker="o",
    label="NASDAQ"
)
plt.axvline(0, color="red", linestyle="--", label="Jour annonce")
plt.title("Comparaison des rendements anormaux cumulés : S&P 500 vs NASDAQ (fenêtre 30 jours)")
plt.xlabel("Jours autour de l'événement")
plt.ylabel("Rendement cumulé anormal (%)")
plt.legend()
plt.show()

# ================== 6. Corrélation mobile long terme ==================
# --- S&P 500 ---
merged_sp500 = pd.merge_asof(sp500.sort_index(), fed_rate.sort_values("Date"), left_index=True, right_on="Date")
merged_sp500.set_index("Date", inplace=True)
merged_sp500["RollingCorr_SP500"] = merged_sp500["Return"].rolling(250).corr(merged_sp500["FedRate"].pct_change())

# --- NASDAQ ---
merged_nasdaq = pd.merge_asof(nasdaq.sort_index(), fed_rate.sort_values("Date"), left_index=True, right_on="Date")
merged_nasdaq.set_index("Date", inplace=True)
merged_nasdaq["RollingCorr_NASDAQ"] = merged_nasdaq["Return"].rolling(250).corr(merged_nasdaq["FedRate"].pct_change())

# --- Visualisation ---
plt.figure(figsize=(12, 6))
plt.plot(merged_sp500.index, merged_sp500["RollingCorr_SP500"], label="S&P 500")
plt.plot(merged_nasdaq.index, merged_nasdaq["RollingCorr_NASDAQ"], label="NASDAQ")
plt.title("Corrélation mobile (250 jours) : S&P 500 vs NASDAQ / FedRate")
plt.xlabel("Date")
plt.ylabel("Corrélation")
plt.legend()
plt.show()
