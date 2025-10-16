import pandas as pd
from pathlib import Path
from collections import Counter
import ast

# =============================
# 1️⃣ Thiết lập thư mục và dữ liệu
# =============================
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# Đọc file transactions
trans_df = pd.read_csv(OUT_DIR / "transactions.csv", dtype={"InvoiceNo": str, "Description": object})

# Parse danh sách sản phẩm
def parse_items(s):
    try:
        val = ast.literal_eval(s)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        return [x.strip() for x in str(s).split(",") if x.strip()]

if "Items" not in trans_df.columns:
    trans_df["Items"] = trans_df["Description"].apply(parse_items)
else:
    trans_df["Items"] = trans_df["Items"].apply(parse_items)

# =============================
# 2️⃣ Giới hạn top sản phẩm phổ biến
# =============================
counter = Counter()
for items in trans_df["Items"]:
    counter.update(set(items))

TOP_K = 200
popular = [p for p, _ in counter.most_common(TOP_K)]

# =============================
# 3️⃣ One-Hot Encoding
# =============================
ohe = []
for items in trans_df["Items"]:
    s = set(items)
    ohe.append({p: (1 if p in s else 0) for p in popular})
ohe_df = pd.DataFrame(ohe)
ohe_df.index = trans_df["InvoiceNo"]

# =============================
# 4️⃣ FP-Growth
# =============================
try:
    from mlxtend.frequent_patterns import fpgrowth, association_rules
except ImportError:
    raise SystemExit("❌ Bạn cần cài thư viện mlxtend: pip install mlxtend")

print("🔍 Đang chạy FP-Growth...")

ohe_bool = ohe_df.astype(bool)

# min_support có thể điều chỉnh (ví dụ 0.01 = 1%)
frequent = fpgrowth(ohe_bool, min_support=0.01, use_colnames=True)
print(f"✅ Tìm thấy {len(frequent)} tập phổ biến")

# Sinh luật kết hợp
rules = association_rules(frequent, metric="confidence", min_threshold=0.3)
rules = rules.sort_values(["lift", "confidence"], ascending=False)

# Lưu toàn bộ luật
rules.to_csv(OUT_DIR / "association_rules_all.csv", index=False)

# =============================
# 5️⃣ Lọc luật hành động (actionable)
# =============================
actionable = rules[(rules["lift"] > 1.2) & (rules["confidence"] > 0.4)]
actionable.to_csv(OUT_DIR / "association_rules_actionable.csv", index=False)

print("✅ FP-Growth hoàn tất.")
print(f"📊 Tổng số luật hành động: {len(actionable)}")
print("📁 Đã lưu tại:", OUT_DIR / "association_rules_actionable.csv")