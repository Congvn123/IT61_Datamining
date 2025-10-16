# mine_rules.py
import pandas as pd
from pathlib import Path
import math

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

trans_df = pd.read_csv(OUT_DIR / "transactions.csv", dtype={"InvoiceNo": str, "Description": object})
# parse Items column if needed (it was a list string); if saved as list, adapt parsing.
# Here assume transactions.csv has 'Items' column or 'Description' column as list
if "Description" in trans_df.columns and trans_df["Description"].dtype == object:
    # If saved as "['a','b']" strings, try ast
    import ast
    def parse_items(s):
        try:
            val = ast.literal_eval(s)
            if isinstance(val, list):
                return [str(x) for x in val]
        except Exception:
            # fallback: split by comma
            return [x.strip() for x in str(s).split(",") if x.strip()]
    trans_df["Items"] = trans_df["Description"].apply(parse_items)
else:
    trans_df["Items"] = trans_df["Items"].apply(lambda x: x if isinstance(x, list) else [])

# Build top-K product list to reduce size
from collections import Counter
counter = Counter()
for items in trans_df["Items"]:
    counter.update(set(items))
TOP_K = 200
popular = [p for p,_ in counter.most_common(TOP_K)]

# Create one-hot DataFrame (rows=transactions, cols=popular)
ohe = []
for items in trans_df["Items"]:
    s = set(items)
    ohe.append({p: (1 if p in s else 0) for p in popular})
ohe_df = pd.DataFrame(ohe)
ohe_df.index = trans_df["InvoiceNo"]

# Try mlxtend
use_mlxtend = True
try:
    from mlxtend.frequent_patterns import apriori, association_rules
except Exception:
    use_mlxtend = False

if use_mlxtend:
    ohe_bool = ohe_df.astype(bool)
    frequent = apriori(ohe_bool, min_support=0.01, use_colnames=True)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.3)
    rules = rules.sort_values(["lift","confidence"], ascending=False)
    rules.to_csv(OUT_DIR / "association_rules_all.csv", index=False)
else:
    # Simple Apriori (size<=3)
    import math
    from itertools import combinations
    trans_list = [[i for i in items if i in popular] for items in trans_df["Items"]]
    trans_list = [list(set(t)) for t in trans_list if t]
    N = len(trans_list)
    min_support = 0.01
    min_count = math.ceil(min_support * N)

    # count 1-item
    from collections import Counter
    c1 = Counter()
    for t in trans_list:
        for it in t:
            c1[it] += 1
    L1 = {frozenset([k]): v for k,v in c1.items() if v >= min_count}

    def count_support(cands):
        counts = Counter()
        for t in trans_list:
            s = set(t)
            for c in cands:
                if c.issubset(s):
                    counts[c] += 1
        return {c:cnt for c,cnt in counts.items() if cnt >= min_count}

    freq = dict(L1)
    prev = set(L1.keys())
    for k in [2,3]:
        # generate candidates
        cand = set()
        prev_list = list(prev)
        for i in range(len(prev_list)):
            for j in range(i+1,len(prev_list)):
                union = prev_list[i] | prev_list[j]
                if len(union)==k:
                    cand.add(union)
        Lk = count_support(cand)
        if not Lk:
            break
        freq.update(Lk)
        prev = set(Lk.keys())

    # generate rules
    rules_rows = []
    for itemset,cnt in freq.items():
        if len(itemset)<2: continue
        support = cnt / N
        items = list(itemset)
        for r in range(1,len(items)):
            from itertools import combinations
            for ante in combinations(items, r):
                antecedent = frozenset(ante)
                consequent = itemset - antecedent
                antecedent_count = freq.get(antecedent,0)
                if antecedent_count==0: continue
                confidence = cnt / antecedent_count
                consequent_count = freq.get(consequent,0)
                lift = confidence / ((consequent_count/N) if consequent_count>0 else 1e-9)
                rules_rows.append({
                    "antecedents": ",".join(sorted(list(antecedent))),
                    "consequents": ",".join(sorted(list(consequent))),
                    "support": support,
                    "confidence": confidence,
                    "lift": lift
                })
    pd.DataFrame(rules_rows).sort_values(["lift","confidence"], ascending=False).to_csv(OUT_DIR / "association_rules_all.csv", index=False)

# Postprocess: filter actionable rules
rules_all = pd.read_csv(OUT_DIR / "association_rules_all.csv")
actionable = rules_all[(rules_all["lift"]>1.2) & (rules_all["confidence"]>0.4)]
actionable.to_csv(OUT_DIR / "association_rules_actionable.csv", index=False)
print("Mining done. Saved actionable rules:", actionable.shape[0])
