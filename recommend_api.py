# recommend_api.py
from flask import Flask, request, jsonify
import pandas as pd

app = Flask(__name__)
RULES = pd.read_csv("outputs/association_rules_actionable.csv")

# Normalize string matching if needed
def suggest_for_products(products):
    # products: list of product names
    # find rules where antecedents subset of products
    preds = []
    for _, row in RULES.iterrows():
        antecedents = [a.strip() for a in str(row['antecedents']).split(",") if a.strip()]
        if set(antecedents).issubset(set(products)):
            preds.append({
                "antecedents": antecedents,
                "consequents": [c.strip() for c in str(row['consequents']).split(",") if c.strip()],
                "support": float(row["support"]),
                "confidence": float(row["confidence"]),
                "lift": float(row["lift"])
            })
    # sort by lift, confidence
    preds = sorted(preds, key=lambda x: ( -x["lift"], -x["confidence"]))
    return preds

@app.route("/suggest", methods=["POST"])
def suggest():
    body = request.json
    products = body.get("products", [])
    if isinstance(products, str):
        products = [products]
    suggestions = suggest_for_products(products)
    return jsonify({"count": len(suggestions), "suggestions": suggestions[:10]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
