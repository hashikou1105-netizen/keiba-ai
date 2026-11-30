"""新馬戦専用のAI（まだ走ったことがない馬を、血統・騎手・厩舎で予想する）
使い方: python src/shinba.py test                              血統あり・なしを比べる（2025年7月〜でテスト）
        python src/shinba.py <YYYY-MM-DD> <race_id> [race_id ...]   新馬戦を予想する
"""
import os, re, sys, time
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import pedigree as PED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
MODE = sys.argv[1]
DATE = MODE if MODE != "test" else "2099-01-01"
RACES = sys.argv[2:]

# 出馬表の読み取りは predict_race.py と同じものを使う
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://race.netkeiba.com/"}
find = lambda p, t: (re.search(p, t).group(1) if re.search(p, t) else None)
BABA = {"稍": "稍重", "不": "不良", "重": "重", "良": "良"}
src = open(os.path.join(ROOT, "src", "predict_race.py")).read()
exec("def get(url):" + src.split("def get(url):")[1].split("# 1. 出馬表")[0])   # get, shutuba, odds

BASE_FEATURES = ["騎手の3着以内率", "騎手の騎乗数", "調教師の3着以内率", "調教師の出走数",
                 "騎手の新馬3着以内率", "調教師の新馬3着以内率",
                 "枠番", "馬番", "出走頭数", "斤量", "体重", "性別", "コース", "場", "距離", "月"]
PED_FEATURES = ["父の3着以内率", "父の新馬3着以内率", "父の同じコースの3着以内率", "父の同じ距離区分の3着以内率",
                "父の新馬出走数", "母父の3着以内率", "母父の同じコースの3着以内率",
                "母の子の3着以内率", "母の子の出走数", "母の子の勝ち星"]
CATS = ["性別", "コース", "場"]


def load():
    df = F.load_results()
    df = df[df["海外"] == 0]
    if MODE != "test":
        ents = [shutuba(rid)[0] for rid in RACES]
        df = pd.concat([df, pd.concat(ents, ignore_index=True).assign(海外=0)], ignore_index=True)
    for c in ["枠番", "馬番", "斤量", "距離", "出走頭数"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = F.clean(df)
    df["3着以内"] = (df["着順"] <= 3).astype(float)
    df.loc[df["着順"].isna(), "3着以内"] = np.nan      # これから走るレース
    df["_win"] = (df["着順"] == 1).astype(float).where(df["着順"].notna())
    df["新馬"] = df["レース名"].str.contains("新馬", na=False)
    df["月"] = df["date"].dt.month
    return df


def add_pedigree(df):
    ped = pd.read_csv(PED.SAVE_PATH, dtype=str, encoding="utf-8-sig")
    # 今日走る馬で、まだ血統がない馬は取ってくる
    need = set(df.loc[df["date"] >= DATE, "horse_id"].dropna()) - set(ped["horse_id"])
    for h in need:
        PED.save(PED.get_pedigree(h), PED.SAVE_PATH)
        time.sleep(1)
    if need:
        ped = pd.read_csv(PED.SAVE_PATH, dtype=str, encoding="utf-8-sig")
    return df.merge(ped[["horse_id", "父_id", "母_id", "母父_id"]].drop_duplicates("horse_id"), on="horse_id", how="left")


def add_features(df):
    df = df.sort_values(["date", "race_id", "馬番"]).reset_index(drop=True)
    avg = df["3着以内"].mean()
    tmp = df.assign(**{"3着以内": df["3着以内"].fillna(0)})
    for key, name, cnt in [("jockey_id", "騎手", "騎手の騎乗数"), ("trainer_id", "調教師", "調教師の出走数")]:
        t = F.add_person_history(tmp[["race_id", "馬番", key, "date", "3着以内"]], key, name, cnt)
        df[[f"{name}の3着以内率", cnt]] = t[[f"{name}の3着以内率", cnt]].values
    df["_shin"] = df["3着以内"].where(df["新馬"])        # 新馬戦だけの成績
    df["騎手の新馬3着以内率"] = F.prior_mean(df, ["jockey_id"], "_shin", 30, avg)
    df["調教師の新馬3着以内率"] = F.prior_mean(df, ["trainer_id"], "_shin", 20, avg)

    # 血統：父・母父・母の子どもたちの「前日まで」の成績
    df["父の3着以内率"] = F.prior_mean(df, ["父_id"], "3着以内", 100, avg)
    df["父の新馬3着以内率"] = F.prior_mean(df, ["父_id"], "_shin", 30, avg)
    df["父の同じコースの3着以内率"] = F.prior_mean(df, ["父_id", "コース"], "3着以内", 100, avg)
    df["父の同じ距離区分の3着以内率"] = F.prior_mean(df, ["父_id", "距離区分"], "3着以内", 100, avg)
    first = (df["新馬"] & df["着順"].notna()).astype(int)
    df["母父の3着以内率"] = F.prior_mean(df, ["母父_id"], "3着以内", 100, avg)
    df["母父の同じコースの3着以内率"] = F.prior_mean(df, ["母父_id", "コース"], "3着以内", 100, avg)
    df["母の子の3着以内率"] = F.prior_mean(df, ["母_id"], "3着以内", 10, avg)
    ok = df["着順"].notna().astype(int)
    for key, col, val in [("父_id", "父の新馬出走数", first), ("母_id", "母の子の出走数", ok),
                          ("母_id", "母の子の勝ち星", df["_win"].fillna(0))]:
        day = df.assign(_v=val).groupby([key, "date"])["_v"].sum()     # 前日までの合計
        past = day.groupby(level=0).cumsum() - day
        df[col] = df.set_index([key, "date"]).index.map(past.to_dict()).astype(float)
    for c in PED_FEATURES:
        key = "母父_id" if c.startswith("母父") else "母_id" if c.startswith("母の") else "父_id"
        df.loc[df[key].isna(), c] = np.nan
    for c in CATS:
        df[c] = df[c].astype("category")
    return df


P = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 100,
     "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}


def train(data, feats, rounds=None, valid=None):
    ms = []
    for seed in range(3):
        if valid is not None:
            m = lgb.train({**P, "seed": seed}, lgb.Dataset(data[feats], data["3着以内"]), 3000,
                          valid_sets=[lgb.Dataset(valid[feats], valid["3着以内"])],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            m = lgb.train({**P, "seed": seed}, lgb.Dataset(data[feats], data["3着以内"]), rounds)
        ms.append(m)
    return ms


def predict(ms, data, feats):
    p = np.mean([m.predict(data[feats]) for m in ms], axis=0)
    return p / pd.Series(p, index=data.index).groupby(data["race_id"]).transform("sum").values * 3


df = add_features(add_pedigree(load()))
shin = df[df["新馬"]]
past = shin[(shin["date"] < DATE) & shin["3着以内"].notna() & (shin["date"] >= "2015-01-01")]

if MODE == "test":
    tr, te = past[past["date"] < "2025-07-01"], past[past["date"] >= "2025-07-01"]
    fit, va = tr[tr["date"] < "2024-07-01"], tr[tr["date"] >= "2024-07-01"]
    print(f"学習 {tr['race_id'].nunique()}レース / テスト {te['race_id'].nunique()}レース（2025年7月〜）")
    pop = te[pd.to_numeric(te["人気"], errors="coerce") == 1]["3着以内"].mean()
    print(f"（参考）1番人気の3着以内率: {pop:.1%}")
    for label, feats in [("血統なし", BASE_FEATURES), ("血統あり", BASE_FEATURES + PED_FEATURES)]:
        ms = train(fit, feats, valid=va)
        ms = train(tr, feats, rounds=int(np.mean([m.best_iteration for m in ms])))
        t = te.assign(p=predict(ms, te, feats))
        top = t.loc[t.groupby("race_id")["p"].idxmax()]
        print(f"{label}: AUC {roc_auc_score(t['3着以内'], t['p']):.4f}  AI1位の3着以内率 {top['3着以内'].mean():.1%}")
        if label == "血統あり":
            imp = pd.Series(np.mean([m.feature_importance("gain") for m in ms], axis=0), index=feats).sort_values(ascending=False)
            print("よく使ったヒント:", "、".join(imp.index[:8]))
else:
    feats = BASE_FEATURES + PED_FEATURES
    fit, va = past[past["date"] < "2025-07-01"], past[past["date"] >= "2025-07-01"]
    ms = train(fit, feats, valid=va)
    ms = train(past, feats, rounds=int(np.mean([m.best_iteration for m in ms])))
    today = df[df["race_id"].isin(RACES)].copy()
    today["確率"] = predict(ms, today, feats)
    ped = pd.read_csv(PED.SAVE_PATH, dtype=str, encoding="utf-8-sig").drop_duplicates("horse_id").set_index("horse_id")
    for rid in RACES:
        r = today[today["race_id"] == rid].sort_values("確率", ascending=False)
        o = odds(rid)
        place = {"05": "東京", "06": "中山", "08": "京都", "09": "阪神", "07": "中京"}.get(rid[4:6], "")
        print(f"\n■ {place}{int(rid[10:])}R {r['レース名'].iloc[0]} {r['コース'].iloc[0]}{int(r['距離'].iloc[0])}m {len(r)}頭")
        for i, (_, x) in enumerate(r.iterrows(), 1):
            pe = ped.loc[x["horse_id"]] if x["horse_id"] in ped.index else {}
            od = o.get(int(x["馬番"]), ("", ""))
            print(f"  {i:2d}位 {int(x['馬番']):2d} {x['馬名']}（{x['騎手']}）{x['確率']:.0%}  "
                  f"父{pe.get('父', '?')} 母{pe.get('母', '?')} 母父{pe.get('母父', '?')}  {od[0]}倍 {od[1]}人気")
