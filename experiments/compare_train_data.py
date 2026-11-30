"""学ばせるレースを変えると、重賞の予想は良くなるか
2023年までで勉強（2024年で小テスト）、2025年〜でテスト。乱数を変えた LightGBM 3つの平均（今のAIと同じ作り方）
使い方: keiba_AI フォルダで  .venv/bin/python experiments/compare_train_data.py
"""
import sys
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
import features as F
exec(open("src/train.py").read().split("def load_fukusho")[0].split("from features import make_features")[1])   # FEATURES, CATEGORIES

P = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 100,
     "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}

df = F.add_new_history(F.add_form_history(F.make_features()))
for c in CATEGORIES:
    df[c] = df[c].astype("category")
race = df.groupby("race_id")
df = df[~(df["レース名"].str.contains("新馬", na=False) | (df["コース"] == "障")
          | ((race["年齢"].transform("max") == 2) & (df["date"].dt.month <= 9)) | (df["海外"] == 1))].copy()
df["R"] = df["race_id"].str[-2:].astype(int)
cls = df["レースの格"]   # 1着の本賞金（万円）：未勝利 約560、1勝 約800、2勝 約1150、3勝 約1600、OP 約1900〜、重賞 4000〜
train = df[df["date"] < "2024-01-01"]
valid = df[(df["date"] >= "2024-01-01") & (df["date"] < "2025-01-01")]
test = df[df["date"] >= "2025-01-01"].copy()


def weight(d):
    """上のクラスほど重く学ばせる"""
    c = d["レースの格"]
    return np.select([c >= 4000, c >= 1500, c >= 1100], [4.0, 2.0, 1.5], 1.0)


CASES = {   # 名前: (学ばせるレースの条件, 重みを付けるか)
    "全部（今）": (lambda d: d["R"] > 0, False),
    "8R以降だけ": (lambda d: d["R"] >= 8, False),
    "2勝クラス以上だけ": (lambda d: d["レースの格"] >= 1100, False),
    "3勝クラス以上だけ": (lambda d: d["レースの格"] >= 1500, False),
    "全部＋上のクラスを重く": (lambda d: d["R"] > 0, True),
}


def run(cond, use_w):
    tr, va = train[cond(train)], valid[cond(valid)]
    w_tr = weight(tr) if use_w else None
    w_va = weight(va) if use_w else None
    preds = []
    for seed in range(3):
        m = lgb.train({**P, "seed": seed}, lgb.Dataset(tr[FEATURES], tr["3着以内"], weight=w_tr), 3000,
                      valid_sets=[lgb.Dataset(va[FEATURES], va["3着以内"], weight=w_va)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        preds.append(m.predict(test[FEATURES], num_iteration=m.best_iteration))
    return np.mean(preds, axis=0), len(tr)


fuku = pd.concat([pd.read_csv(f, dtype={"race_id": str, "馬番": str}) for f in sorted(__import__("glob").glob("data/payouts_*.csv"))])
fuku = fuku[fuku["券種"] == "複勝"].assign(馬番=lambda x: x["馬番"].astype(int)).groupby(["race_id", "馬番"])["払戻"].sum()
test["複勝"] = [fuku.get((r, int(h)), 0) for r, h in zip(test["race_id"], test["馬番"])]

GROUPS = {"重賞": test["レースの格"] >= 4000, "OP・3勝": (test["レースの格"] >= 1500) & (test["レースの格"] < 4000),
          "8R以降": test["R"] >= 8, "全部": test["R"] > 0}
rows, tops = [], {}
for name, (cond, use_w) in CASES.items():
    test[name], n = run(cond, use_w)
    row = {"学ばせ方": name, "学んだ頭数": n}
    for g, mask in GROUPS.items():
        d = test[mask]
        top = d.loc[d.groupby("race_id")[name].idxmax()]
        if g == "重賞":
            tops[name] = top.set_index("race_id")["3着以内"]
            row["重賞 複勝回収率"] = top["複勝"].sum() / (100 * len(top))
        row[f"{g} AUC"] = roc_auc_score(d["3着以内"], d[name])
        row[f"{g} AI1位"] = top["3着以内"].mean()
    rows.append(row)
    print(row, flush=True)

res = pd.DataFrame(rows)
res.to_csv("experiments/results/compare_train_data.csv", index=False, encoding="utf-8-sig")
test[["race_id", "date", "R", "馬番", "人気", "レースの格", "3着以内", "複勝"] + list(CASES)].to_pickle("experiments/results/compare_train_data_preds.pkl")
print(f"\nテスト：2025年〜 {test['race_id'].nunique()}レース（重賞 {GROUPS['重賞'].pipe(lambda m: test.loc[m, 'race_id'].nunique())}レース）")
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))

# 重賞のAI1位の差は偶然か？（レースを選び直して1000回計算）
rng = np.random.default_rng(0)
base = tops["全部（今）"]
print("\n重賞のAI1位の3着以内率：今との差（95%の範囲）")
for name in list(CASES)[1:]:
    diff = (tops[name] - base).values
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
    print(f"  {name:<14} {diff.mean():+.1%}  （{np.percentile(boots, 2.5):+.1%} 〜 {np.percentile(boots, 97.5):+.1%}）")
