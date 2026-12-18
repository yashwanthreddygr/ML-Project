"""
NUTRIFIND – Smart Food & Nutrition Recommendation System
Main Streamlit entry point providing quick system overview and navigation across all 10 pages.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import get_dataset_profile, get_evaluation_metrics
from utils.theme import render_header, render_kpi_card, setup_page

setup_page("Home", icon="🥗")
render_header(
    "NUTRIFIND – Smart Food & Nutrition Recommendation System",
    "Discover Food. Understand Nutrition. Syllabus-aligned Machine Learning (2023 Scheme) powered by Logistic Regression & Gaussian Naive Bayes.",
    badge="HOME • SYSTEM HUB",
)

profile = get_dataset_profile()
metrics = get_evaluation_metrics()
lr_m = metrics.get("Logistic Regression", {})
gnb_m = metrics.get("Gaussian Naive Bayes", {})

c1, c2, c3, c4 = st.columns(4)
render_kpi_card(c1, "Raw Dataset Records", f"{profile['raw_rows']:,}", f"{profile['raw_cols']} original columns")
render_kpi_card(c2, "Cleaned Recipes", f"{profile['clean_rows']:,}", f"{profile['labeled_rows_for_ml']:,} ML-labeled")
render_kpi_card(c3, "Logistic Regression Acc", f"{lr_m.get('test_accuracy', 0)*100:.2f}%", f"Weighted F1: {lr_m.get('f1_weighted', 0)*100:.2f}%")
render_kpi_card(c4, "Gaussian Naive Bayes Acc", f"{gnb_m.get('test_accuracy', 0)*100:.2f}%", f"Weighted F1: {gnb_m.get('f1_weighted', 0)*100:.2f}%")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="nf-card">
        <h3>Welcome to NUTRIFIND</h3>
        <p>
            NUTRIFIND combines supervised classification (<b>Module 3: Logistic Regression</b> and
            <b>Module 4: Gaussian Naive Bayes for Continuous Attributes</b>) with TF-IDF cosine similarity
            and nutritional alignment to recommend recipes, inspect full macro/micronutrient breakdowns,
            scale ingredient quantities for production servings, and compare real held-out model metrics.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Application Modules (10 Pages)")
pages = [
    ("pages/1_Dashboard.py", "1. Dashboard", "System overview, dataset KPIs, recent recommendations & quick launch."),
    ("pages/2_Algorithm_Selection.py", "2. Algorithm Selection", "Compare cards, inspect theory & retrain/select LR or GaussianNB."),
    ("pages/3_Food_Preferences.py", "3. Food Preferences", "Input cuisine, available/excluded ingredients, dietary & macro goals."),
    ("pages/4_Predictions.py", "4. Predictions", "ML category predictions, match scores, probabilities & algorithm comparison."),
    ("pages/5_Nutrition_Analysis.py", "5. Nutrition Analysis", "Per-serving macros, vitamins, minerals & multi-recipe comparison."),
    ("pages/6_Data_Visualization.py", "6. Data Visualization", "Interactive Plotly charts: calories, protein, correlations & cuisines."),
    ("pages/7_Production.py", "7. Production", "Recipe serving scaler, ingredient quantities & scaled nutrition."),
    ("pages/8_Analytics.py", "8. Analytics", "Confusion matrices, precision/recall/F1, train vs test & model comparison."),
    ("pages/9_Dataset_Explorer.py", "9. Dataset Explorer", "Searchable table, schema, missing-value & duplicate audit."),
    ("pages/10_Model_Workflow.py", "10. Model Workflow", "12-step ML architecture diagram and syllabus algorithm explanations."),
]

cols = st.columns(2)
for idx, (path, label, desc) in enumerate(pages):
    with cols[idx % 2]:
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(desc)
            st.page_link(path, label=f"Open {label}", icon="➡️")
