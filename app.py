import glob
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Jev (TypeSafe) ή LLM; | ΑΠΕ-ΜΠΕ",
    page_icon="📰",
    layout="wide",
)

CATEGORIES = ["Κόσμος", "Πολιτική", "Ελλάδα", "Οικονομία", "Πολιτισμός", "Επιστήμη"]

RAW_WEIGHTS = {
    "Κόσμος": 35.70,
    "Πολιτική": 26.63,
    "Ελλάδα": 24.91,
    "Οικονομία": 7.27,
    "Πολιτισμός": 3.66,
    "Επιστήμη": 1.82,
}
TOTAL_W = sum(RAW_WEIGHTS.values())
NORM_WEIGHTS = {k: v / TOTAL_W for k, v in RAW_WEIGHTS.items()}


@st.cache_data
def load_data():
    jev_df = pd.read_csv("jev_results.csv")
    llm_df = pd.read_csv("llm_results.csv")

    jev_df["id"] = jev_df["id"].astype(str).str.strip()
    llm_df["id"] = llm_df["id"].astype(str).str.strip()
    llm_df = llm_df.drop_duplicates(subset=["id"])

    llm_cols = ["id", "llm_pred", "llm_time_sec"]
    if "llm_cost_usd" in llm_df.columns:
        llm_cols.append("llm_cost_usd")

    merged = pd.merge(jev_df, llm_df[llm_cols], on="id", how="inner")
    if "jev_cost_usd" not in merged.columns:
        merged["jev_cost_usd"] = 0.0
    if "llm_cost_usd" not in merged.columns:
        merged["llm_cost_usd"] = 0.0

    dis_file = "disagreements_50.csv"
    if not os.path.exists(dis_file):
        matches = glob.glob("*disagreements*.csv")
        dis_file = matches[0] if matches else None

    dis_df = pd.read_csv(dis_file) if dis_file else pd.DataFrame()
    if not dis_df.empty and "human_winner" in dis_df.columns:
        dis_df["human_winner"] = dis_df["human_winner"].fillna("").astype(str).str.strip()

    return merged, dis_df


@st.cache_resource
def build_local_classifier(titles, labels):
    class_doc_counts = Counter(labels)
    word_counts = defaultdict(Counter)
    total_words = Counter()
    vocab = set()

    for title, label in zip(titles, labels):
        tokens = re.findall(r"[α-ωάέήίόύώϊϋΐΰa-z0-9]{2,}", str(title).lower())
        for tok in tokens:
            word_counts[label][tok] += 1
            total_words[label] += 1
            vocab.add(tok)

    return class_doc_counts, word_counts, total_words, len(vocab), len(titles)


def predict_local_jev(title, model_pack):
    t0 = time.perf_counter()
    class_doc_counts, word_counts, total_words, vocab_size, total_docs = model_pack
    tokens = re.findall(r"[α-ωάέήίόύώϊϋΐΰa-z0-9]{2,}", str(title).lower())

    best_cat = "Ελλάδα"
    best_score = -1e18
    for cat, doc_cnt in class_doc_counts.items():
        score = math.log(doc_cnt / total_docs)
        denom = total_words[cat] + vocab_size
        for tok in tokens:
            score += math.log((word_counts[cat][tok] + 1) / denom)
        if score > best_score:
            best_score = score
            best_cat = cat

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return best_cat, elapsed_ms


def predict_gemini_live(title, api_key):
    t0 = time.perf_counter()
    prompt = (
        "Είσαι συντάκτης του ΑΠΕ-ΜΠΕ. Κατάταξε τον παρακάτω τίτλο είδησης αυστηρά "
        "σε ΜΙΑ από τις 6 κατηγορίες: Πολιτική, Κόσμος, Ελλάδα, Οικονομία, Πολιτισμός, Επιστήμη. "
        f"Απάντησε μόνο με το όνομα της κατηγορίας.\n\nΤίτλος: {title}"
    )
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")

    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.1-flash-lite"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                elapsed_ms = (time.perf_counter() - t0) * 1000
                for c in CATEGORIES:
                    if c.lower() in raw.lower():
                        return c, elapsed_ms
                return raw, elapsed_ms
        except Exception:
            continue
    raise RuntimeError("Αποτυχία κλήσης στο Gemini API. Έλεγξε το API Key.")


merged_df, dis_df = load_data()

# Sidebar
with st.sidebar:
    st.header("Ρυθμίσεις & Πληροφορίες")
    st.metric("Αξιολογημένοι Τίτλοι", f"{len(merged_df)} / 600")
    api_key_input = st.text_input(
        "Gemini API Key (προαιρετικό για Live δοκιμή)",
        type="password",
        placeholder="Επικόλλησε API Key...",
    )
    st.divider()
    st.subheader("Πραγματικά Βάρη ΑΠΕ-ΜΠΕ (2018–2026)")
    weights_table = pd.DataFrame(
        [{"Κατηγορία": k, "Ποσοστό (%)": v} for k, v in RAW_WEIGHTS.items()]
    )
    st.dataframe(weights_table, hide_index=True, use_container_width=True)

# Header
st.title("📰 Jev (TypeSafe) ή LLM; Σύγκριση Ταξινόμησης Ειδήσεων ΑΠΕ-ΜΠΕ")
st.caption(
    "Αξιολόγηση σε δείγμα 600 τίτλων ΑΠΕ-ΜΠΕ (100 ανά κατηγορία) ως προς Σταθμισμένη Ακρίβεια, Ταχύτητα, Κόστος & Ποιότητα Διαφωνιών."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 1. Σύγκριση & Μετρικές",
        "🔍 2. Ανάλυση Σφαλμάτων",
        "⚖️ 3. Αξιολόγηση 50 Διαφωνιών",
        "🧪 4. Live Δοκιμή Τίτλου",
    ]
)

# Compute metrics
def compute_metrics(df, pred_col, time_col, cost_col):
    cat_acc = {}
    for c in CATEGORIES:
        sub = df[df["true_category"] == c]
        cat_acc[c] = (sub[pred_col] == sub["true_category"]).mean() if len(sub) > 0 else 0.0
    weighted_acc = sum(cat_acc[c] * NORM_WEIGHTS[c] for c in CATEGORIES) * 100
    simple_acc = (df[pred_col] == df["true_category"]).mean() * 100
    total_time = df[time_col].sum()
    avg_ms = (total_time / len(df)) * 1000
    total_cost = df[cost_col].sum()
    cost_10k = (total_cost / len(df)) * 10000
    return cat_acc, weighted_acc, simple_acc, total_time, avg_ms, total_cost, cost_10k


jev_cat, jev_w, jev_s, jev_t, jev_ms, jev_c, jev_10k = compute_metrics(
    merged_df, "jev_pred", "jev_time_sec", "jev_cost_usd"
)
llm_cat, llm_w, llm_s, llm_t, llm_ms, llm_c, llm_10k = compute_metrics(
    merged_df, "llm_pred", "llm_time_sec", "llm_cost_usd"
)

with tab1:
    st.subheader("Συγκεντρωτικά Αποτελέσματα")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Σταθμισμένη Ακρίβεια (Jev)", f"{jev_w:.2f}%", f"{jev_w - llm_w:+.2f}% vs LLM")
    c2.metric("Σταθμισμένη Ακρίβεια (LLM)", f"{llm_w:.2f}%", f"{llm_w - jev_w:+.2f}% vs Jev")
    speedup = int(round(llm_t / jev_t)) if jev_t > 0 else 0
    c3.metric("Ταχύτητα Jev vs LLM", f"{jev_t:.2f}s", f"{speedup}x ταχύτερο")
    c4.metric("Κόστος (Jev / LLM)", "$0.000", f"+${llm_c:.5f} για LLM")

    summary_df = pd.DataFrame(
        [
            {
                "Μέθοδος": "Jev (TypeSafe Classifier)",
                "Σταθμισμένη Ακρίβεια (%)": round(jev_w, 2),
                "Απλή Ακρίβεια (%)": round(jev_s, 2),
                "Συνολικός Χρόνος (s)": round(jev_t, 3),
                "Μ.Ο. Χρόνου / Τίτλο (ms)": round(jev_ms, 2),
                "Συνολικό Κόστος ($)": round(jev_c, 5),
                "Εκτιμώμενο Κόστος / 10.000 άρθρα ($)": round(jev_10k, 3),
            },
            {
                "Μέθοδος": "LLM (Google Gemini)",
                "Σταθμισμένη Ακρίβεια (%)": round(llm_w, 2),
                "Απλή Ακρίβεια (%)": round(llm_s, 2),
                "Συνολικός Χρόνος (s)": round(llm_t, 2),
                "Μ.Ο. Χρόνου / Τίτλο (ms)": round(llm_ms, 1),
                "Συνολικό Κόστος ($)": round(llm_c, 5),
                "Εκτιμώμενο Κόστος / 10.000 άρθρα ($)": round(llm_10k, 3),
            },
        ]
    )
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    st.subheader("Ακρίβεια ανά Θεματική Κατηγορία (%)")
    chart_rows = []
    for c in CATEGORIES:
        chart_rows.append({"Κατηγορία": c, "Μέθοδος": "Jev (TypeSafe)", "Ακρίβεια (%)": round(jev_cat[c] * 100, 1)})
        chart_rows.append({"Κατηγορία": c, "Μέθοδος": "LLM (Gemini)", "Ακρίβεια (%)": round(llm_cat[c] * 100, 1)})
    chart_df = pd.DataFrame(chart_rows)

    grouped_chart = (
        alt.Chart(chart_df)
        .mark_bar(size=36)
        .encode(
            x=alt.X("Μέθοδος:N", axis=None),
            y=alt.Y("Ακρίβεια (%):Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Μέθοδος:N",
                scale=alt.Scale(domain=["Jev (TypeSafe)", "LLM (Gemini)"], range=["#0068C9", "#83C9FF"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            column=alt.Column(
                "Κατηγορία:N",
                sort=CATEGORIES,
                header=alt.Header(titleOrient="bottom", labelOrient="bottom", title=None),
            ),
            tooltip=["Κατηγορία", "Μέθοδος", "Ακρίβεια (%)"],
        )
        .properties(width=95, height=320)
    )
    st.altair_chart(grouped_chart)

with tab2:
    st.subheader("Πίνακες Σύγχυσης (Confusion Matrices)")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Jev (TypeSafe Classifier)**")
        cm_jev = pd.crosstab(
            merged_df["true_category"],
            merged_df["jev_pred"],
            rownames=["Πραγματική"],
            colnames=["Πρόβλεψη Jev"],
        ).reindex(index=CATEGORIES, columns=CATEGORIES, fill_value=0)
        st.dataframe(cm_jev, use_container_width=True)

    with col_right:
        st.markdown("**LLM (Google Gemini)**")
        cm_llm = pd.crosstab(
            merged_df["true_category"],
            merged_df["llm_pred"],
            rownames=["Πραγματική"],
            colnames=["Πρόβλεψη LLM"],
        ).reindex(index=CATEGORIES, columns=CATEGORIES, fill_value=0)
        st.dataframe(cm_llm, use_container_width=True)

    st.subheader("Δείγμα Τίτλων με Διαφωνία Προβλέψεων")
    diff_df = merged_df[merged_df["jev_pred"] != merged_df["llm_pred"]][
        ["id", "title", "true_category", "jev_pred", "llm_pred"]
    ].rename(
        columns={
            "id": "ID",
            "title": "Τίτλος Είδησης",
            "true_category": "ΑΠΕ-ΜΠΕ",
            "jev_pred": "Jev",
            "llm_pred": "LLM",
        }
    )
    st.caption(f"Συνολικές διαφωνίες μεταξύ Jev και LLM: {len(diff_df)} από 600 τίτλους.")
    st.dataframe(diff_df.head(30), hide_index=True, use_container_width=True)

with tab3:
    st.subheader("Ποιοτική Αξιολόγηση 50 Κοινών Διαφωνιών")
    st.markdown(
        "Περιπτώσεις όπου **τόσο το Jev όσο και το LLM** έδωσαν διαφορετική κατηγορία από την ετικέτα του ΑΠΕ-ΜΠΕ, "
        "αξιολογημένες χειροκίνητα ως προς την καταλληλότερη κατηγορία."
    )

    if dis_df.empty:
        st.warning("Δεν βρέθηκε το αρχείο disagreements_50.csv.")
    else:
        if "human_winner" in dis_df.columns:
            counts = dis_df["human_winner"].replace("", "Μη αξιολογημένο").value_counts()
            m_cols = st.columns(len(counts))
            for idx_m, (label_m, val_m) in enumerate(counts.items()):
                m_cols[idx_m].metric(f"Νικητής: {label_m}", f"{val_m} / {len(dis_df)}")

        display_cols = [c for c in ["id", "title", "true_category", "jev_pred", "llm_pred", "human_winner"] if c in dis_df.columns]
        edited_df = st.data_editor(
            dis_df[display_cols],
            hide_index=True,
            use_container_width=True,
            column_config={
                "human_winner": st.column_config.SelectboxColumn(
                    "human_winner",
                    options=["ΑΠΕ-ΜΠΕ", "LLM", "Jev", "Κανένας"],
                    required=False,
                )
            },
        )
        csv_bytes = edited_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Λήψη Αξιολογημένων Διαφωνιών (CSV)",
            data=csv_bytes,
            file_name="disagreements_50_evaluated.csv",
            mime="text/csv",
        )

with tab4:
    st.subheader("Live Δοκιμή Ταξινόμησης Νέου Τίτλου")
    sample_title = st.text_input(
        "Πληκτρολόγησε έναν τίτλο είδησης:",
        value="Νέα ευρωπαϊκή χρηματοδότηση 500 εκατ. ευρώ για τις πράσινες επενδύσεις στην Ελλάδα",
    )

    if st.button("Ταξινόμηση Τίτλου", type="primary"):
        if not sample_title.strip():
            st.warning("Γράψε πρώτα έναν τίτλο είδησης.")
        else:
            local_model = build_local_classifier(
                merged_df["title"].tolist(), merged_df["true_category"].tolist()
            )
            jev_live_cat, jev_live_ms = predict_local_jev(sample_title, local_model)

            col_a, col_b = st.columns(2)
            with col_a:
                st.info(f"**Jev (Τοπικός Ταξινομητής):** {jev_live_cat}\n\n⏱️ Χρόνος: `{jev_live_ms:.2f} ms` | 💵 Κόστος: `$0.00`")

            with col_b:
                if api_key_input.strip():
                    try:
                        llm_live_cat, llm_live_ms = predict_gemini_live(sample_title, api_key_input.strip())
                        st.success(f"**LLM (Google Gemini):** {llm_live_cat}\n\n⏱️ Χρόνος: `{llm_live_ms:.0f} ms`")
                    except Exception as err:
                        st.error(str(err))
                else:
                    st.warning("Πρόσθεσε ένα **Gemini API Key** στην αριστερή στήλη για ζωντανή σύγκριση με το LLM.")
