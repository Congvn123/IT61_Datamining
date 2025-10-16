# app_streamlit.py
import streamlit as st
import pandas as pd

RULES = pd.read_csv("outputs/association_rules_actionable.csv")
st.title("Demo: Gợi ý sản phẩm từ Luật kết hợp")

# product list for selection (unique antecedent items)
ant = RULES['antecedents'].str.split(',').explode().str.strip().unique().tolist()
prod = st.selectbox("Chọn sản phẩm để gợi ý:", sorted(ant))

if st.button("Gợi ý"):
    mask = RULES['antecedents'].str.contains(prod)
    suggestions = RULES[mask].sort_values(['lift','confidence'], ascending=False)
    if suggestions.empty:
        st.write("Không có gợi ý cho sản phẩm này.")
    else:
        st.dataframe(suggestions[['antecedents','consequents','support','confidence','lift']].head(10))
