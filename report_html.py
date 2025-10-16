# report_html.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
OUT = Path("outputs")
RULES = pd.read_csv(OUT / "association_rules_actionable.csv")
# Make simple plots
# 1. Top rules by lift
top = RULES.sort_values("lift", ascending=False).head(20)
plt.figure(figsize=(8,6))
sns.barplot(y=top['consequents'].str.slice(0,40), x=top['lift'])
plt.xlabel("Lift")
plt.tight_layout()
plt.savefig(OUT / "top_rules_lift.png")
plt.close()
# Build HTML
html = f"""
<html><head><meta charset='utf-8'><title>Model Report</title></head><body>
<h1>Report: Gợi ý sản phẩm từ luật kết hợp</h1>
<p>Số luật áp dụng: {len(RULES)}</p>
<h2>Top rules (by lift)</h2>
<img src='top_rules_lift.png' style='max-width:800px' />
<h2>Sample rules</h2>
{top.to_html(index=False)}
</body></html>
"""
(OUT / "report.html").write_text(html, encoding="utf-8")
print("Report saved: outputs/report.html")
