"""
Clonal Neoantigen T Cell Analytics Dashboard
Simulates Achilles Therapeutics' PELEUS-inspired pipeline for personalised
cancer immunotherapy: TMB analysis, HLA typing, neoantigen prioritisation,
and single-cell TCR clonotype profiling.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sample_data import generate_all

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PELEUS Neoantigen Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-left: 4px solid #003366;
    padding: 0.8rem 1rem;
    border-radius: 4px;
    margin-bottom: 0.5rem;
}
.section-header {
    color: #003366;
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    patients, neoantigens, clonotypes = generate_all()
    return patients, neoantigens, clonotypes

patients_df, neo_df, clon_df = load_data()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("🧬 PELEUS Analytics")
st.sidebar.markdown("**Clonal Neoantigen T Cell Dashboard**")
st.sidebar.markdown("---")

# Filters
cancer_filter = st.sidebar.multiselect(
    "Cancer Type",
    options=sorted(patients_df["cancer_type"].unique()),
    default=list(patients_df["cancer_type"].unique()),
)
tcr_filter = st.sidebar.multiselect(
    "TCR Response Class",
    options=sorted(patients_df["tcr_response_class"].unique()),
    default=list(patients_df["tcr_response_class"].unique()),
)
tmb_range = st.sidebar.slider(
    "TMB Range (mut/Mb)",
    min_value=float(patients_df["tmb_per_mb"].min()),
    max_value=float(patients_df["tmb_per_mb"].max()),
    value=(float(patients_df["tmb_per_mb"].min()), float(patients_df["tmb_per_mb"].max())),
)
ba_threshold = st.sidebar.slider(
    "Binding Affinity Threshold (nM)",
    min_value=1, max_value=5000, value=500,
    help="Neoantigens with IC50 < threshold are considered strong binders",
)

# Apply filters
filtered_patients = patients_df[
    patients_df["cancer_type"].isin(cancer_filter) &
    patients_df["tcr_response_class"].isin(tcr_filter) &
    patients_df["tmb_per_mb"].between(tmb_range[0], tmb_range[1])
]
filtered_pids = set(filtered_patients["patient_id"])
filtered_neo = neo_df[neo_df["patient_id"].isin(filtered_pids)]
filtered_clon = clon_df[clon_df["patient_id"].isin(filtered_pids)]

st.sidebar.markdown("---")
st.sidebar.metric("Patients in view", len(filtered_patients))
st.sidebar.metric("Neoantigen candidates", len(filtered_neo))
st.sidebar.metric("TCR clonotypes", len(filtered_clon))

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🧬 Clonal Neoantigen T Cell Analytics")
st.markdown(
    "**PELEUS-inspired pipeline** — Tumour Mutation Burden · HLA Typing · "
    "Neoantigen Scoring · TCR Clonotype Profiling · T Cell Therapy Candidate Ranking"
)
st.markdown("---")

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Cohort Overview",
    "🎯 Neoantigen Prioritisation",
    "🔬 Binding Affinity",
    "🦠 TCR Clonotype Analysis",
    "👤 Patient Summary",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — COHORT OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Patient Cohort — PELEUS Clinical Trial")

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Patients", len(filtered_patients))
    k2.metric("Median TMB (mut/Mb)", f"{filtered_patients['tmb_per_mb'].median():.1f}")
    k3.metric("Complete Responses",
              len(filtered_patients[filtered_patients["treatment_response"] == "Complete Response"]))
    k4.metric("Strong TCR Responders",
              len(filtered_patients[filtered_patients["tcr_response_class"] == "Strong Responder"]))
    k5.metric("Priority Neoantigens",
              len(filtered_neo[filtered_neo["is_priority_candidate"]]))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Treatment response donut
        resp_counts = filtered_patients["treatment_response"].value_counts().reset_index()
        resp_counts.columns = ["Response", "Count"]
        color_map = {
            "Complete Response": "#003366",
            "Partial Response": "#2176ae",
            "Stable Disease": "#90be6d",
            "Progressive Disease": "#e63946",
        }
        fig_resp = px.pie(
            resp_counts, names="Response", values="Count",
            title="Treatment Response Distribution",
            color="Response", color_discrete_map=color_map,
            hole=0.45,
        )
        fig_resp.update_traces(textposition="inside", textinfo="percent+label")
        fig_resp.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_resp, use_container_width=True)

    with col2:
        # TMB by cancer type
        fig_tmb = px.box(
            filtered_patients, x="cancer_type", y="tmb_per_mb",
            color="cancer_type",
            title="TMB Distribution by Cancer Type",
            labels={"tmb_per_mb": "TMB (mut/Mb)", "cancer_type": ""},
        )
        fig_tmb.update_layout(showlegend=False, margin=dict(t=40, b=10))
        fig_tmb.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_tmb, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        # TCR response vs treatment response heatmap
        cross = (
            filtered_patients
            .groupby(["tcr_response_class", "treatment_response"])
            .size()
            .reset_index(name="count")
        )
        fig_heat = px.density_heatmap(
            cross, x="treatment_response", y="tcr_response_class", z="count",
            title="TCR Response vs Clinical Outcome",
            labels={"treatment_response": "Clinical Response", "tcr_response_class": "TCR Class"},
            color_continuous_scale="Blues",
        )
        fig_heat.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_heat, use_container_width=True)

    with col4:
        # Age distribution
        fig_age = px.histogram(
            filtered_patients, x="age", nbins=20, color="sex",
            title="Patient Age Distribution by Sex",
            labels={"age": "Age (years)", "count": "Patients"},
            barmode="overlay", opacity=0.75,
            color_discrete_map={"Female": "#e07b9f", "Male": "#2176ae"},
        )
        fig_age.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_age, use_container_width=True)

    # HLA allele frequency
    st.markdown("#### HLA Allele Frequency in Cohort")
    hla_a = filtered_patients["hla_a"].value_counts().reset_index()
    hla_a.columns = ["allele", "count"]; hla_a["locus"] = "HLA-A"
    hla_b = filtered_patients["hla_b"].value_counts().reset_index()
    hla_b.columns = ["allele", "count"]; hla_b["locus"] = "HLA-B"
    hla_all = pd.concat([hla_a, hla_b])
    fig_hla = px.bar(
        hla_all, x="allele", y="count", color="locus",
        title="HLA Allele Prevalence",
        labels={"allele": "HLA Allele", "count": "Patient Count"},
        color_discrete_map={"HLA-A": "#003366", "HLA-B": "#c1440e"},
        barmode="group",
    )
    fig_hla.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_hla, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — NEOANTIGEN PRIORITISATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Neoantigen Candidate Prioritisation")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Candidates", len(filtered_neo))
    c2.metric("Priority Candidates",
              len(filtered_neo[filtered_neo["is_priority_candidate"]]))
    c3.metric("Clonal Neoantigens",
              len(filtered_neo[filtered_neo["is_clonal"]]))
    pct_clonal = (
        filtered_neo["is_clonal"].mean() * 100 if len(filtered_neo) else 0
    )
    c4.metric("Clonality Rate", f"{pct_clonal:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Immunogenicity score distribution — clonal vs sub-clonal
        fig_ig = px.histogram(
            filtered_neo, x="immunogenicity_score", color="is_clonal",
            nbins=30,
            title="Immunogenicity Score: Clonal vs Sub-clonal",
            labels={"immunogenicity_score": "Immunogenicity Score (0–1)",
                    "is_clonal": "Clonal"},
            barmode="overlay", opacity=0.7,
            color_discrete_map={True: "#003366", False: "#90be6d"},
        )
        fig_ig.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_ig, use_container_width=True)

    with col2:
        # Variant class breakdown
        vc_counts = filtered_neo["variant_class"].value_counts().reset_index()
        vc_counts.columns = ["variant_class", "count"]
        fig_vc = px.bar(
            vc_counts, x="variant_class", y="count",
            title="Neoantigen Candidates by Variant Class",
            labels={"variant_class": "Variant Class", "count": "Count"},
            color="count", color_continuous_scale="Blues",
        )
        fig_vc.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_vc, use_container_width=True)

    # Immunogenicity vs expression scatter
    st.markdown("#### Immunogenicity vs Expression — Priority Candidate Map")
    fig_scatter = px.scatter(
        filtered_neo,
        x="expression_tpm", y="immunogenicity_score",
        color="is_priority_candidate",
        size="binding_affinity_nm",
        size_max=15,
        hover_data=["neoantigen_id", "peptide_sequence", "variant_class", "hla_allele"],
        title="Immunogenicity Score vs Gene Expression (bubble = binding affinity)",
        labels={
            "expression_tpm": "Expression (TPM)",
            "immunogenicity_score": "Immunogenicity Score",
            "is_priority_candidate": "Priority",
        },
        color_discrete_map={True: "#003366", False: "#cccccc"},
        log_x=True,
    )
    fig_scatter.add_hline(y=0.65, line_dash="dash", line_color="red",
                          annotation_text="Priority threshold (0.65)")
    fig_scatter.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Top priority neoantigens table
    st.markdown("#### Top Priority Neoantigen Candidates")
    priority_neo = (
        filtered_neo[filtered_neo["is_priority_candidate"]]
        .sort_values("immunogenicity_score", ascending=False)
        [["neoantigen_id", "patient_id", "peptide_sequence", "variant_class",
          "hla_allele", "binding_affinity_nm", "immunogenicity_score", "is_clonal"]]
        .head(20)
        .rename(columns={
            "neoantigen_id": "Neoantigen ID",
            "patient_id": "Patient",
            "peptide_sequence": "Peptide",
            "variant_class": "Variant",
            "hla_allele": "HLA Allele",
            "binding_affinity_nm": "IC50 (nM)",
            "immunogenicity_score": "Immunogenicity",
            "is_clonal": "Clonal",
        })
    )
    priority_neo["Immunogenicity"] = priority_neo["Immunogenicity"].round(3)
    st.dataframe(priority_neo, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BINDING AFFINITY
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("HLA Binding Affinity Analysis")

    binders = filtered_neo[filtered_neo["binding_affinity_nm"] < ba_threshold]
    strong = filtered_neo[filtered_neo["binding_affinity_nm"] < 50]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Binders (<{ba_threshold} nM)", len(binders))
    c2.metric("Strong Binders (<50 nM)", len(strong))
    c3.metric("Median IC50 (nM)", f"{filtered_neo['binding_affinity_nm'].median():.0f}")
    c4.metric("Binding Rate",
              f"{len(binders)/len(filtered_neo)*100:.1f}%" if len(filtered_neo) else "N/A")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Log-scale binding affinity distribution
        fig_ba = px.histogram(
            filtered_neo, x="binding_affinity_nm",
            nbins=50,
            title="Binding Affinity Distribution (log scale)",
            labels={"binding_affinity_nm": "IC50 (nM)"},
            color_discrete_sequence=["#2176ae"],
            log_x=True,
        )
        fig_ba.add_vline(x=ba_threshold, line_dash="dash", line_color="red",
                         annotation_text=f"Threshold ({ba_threshold} nM)")
        fig_ba.add_vline(x=50, line_dash="dot", line_color="orange",
                         annotation_text="Strong binder (50 nM)")
        fig_ba.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_ba, use_container_width=True)

    with col2:
        # Binding affinity by peptide length
        fig_plen = px.box(
            filtered_neo, x="peptide_length", y="binding_affinity_nm",
            color="peptide_length",
            title="IC50 by Peptide Length",
            labels={"peptide_length": "Peptide Length (aa)", "binding_affinity_nm": "IC50 (nM)"},
            log_y=True,
        )
        fig_plen.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_plen, use_container_width=True)

    # Binding by HLA allele
    hla_ba = (
        filtered_neo.groupby("hla_allele")["binding_affinity_nm"]
        .median()
        .reset_index()
        .rename(columns={"binding_affinity_nm": "Median IC50 (nM)"})
        .sort_values("Median IC50 (nM)")
    )
    fig_hla_ba = px.bar(
        hla_ba, x="hla_allele", y="Median IC50 (nM)",
        title="Median Binding Affinity per HLA Allele (lower = better binder)",
        labels={"hla_allele": "HLA Allele"},
        color="Median IC50 (nM)", color_continuous_scale="RdYlGn_r",
    )
    fig_hla_ba.update_layout(showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig_hla_ba, use_container_width=True)

    # Binding + clonality + immunogenicity 3D
    st.markdown("#### Neoantigen Landscape: Binding Affinity × Clonality × Immunogenicity")
    fig_3d = px.scatter_3d(
        filtered_neo.sample(min(500, len(filtered_neo)), random_state=0),
        x="binding_affinity_nm",
        y="immunogenicity_score",
        z="expression_tpm",
        color="is_priority_candidate",
        symbol="is_clonal",
        opacity=0.7,
        labels={
            "binding_affinity_nm": "IC50 (nM)",
            "immunogenicity_score": "Immunogenicity",
            "expression_tpm": "Expression (TPM)",
            "is_priority_candidate": "Priority",
        },
        color_discrete_map={True: "#003366", False: "#cccccc"},
        title="3D Neoantigen Landscape (sample of 500)",
        log_x=True, log_z=True,
    )
    fig_3d.update_layout(margin=dict(t=40, b=10), height=500)
    st.plotly_chart(fig_3d, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TCR CLONOTYPE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Single-Cell TCR Clonotype Profiling")

    reactive = filtered_clon[filtered_clon["is_tumour_reactive"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Clonotypes", len(filtered_clon))
    c2.metric("Tumour-Reactive Clones", len(reactive))
    c3.metric("Reactive Rate",
              f"{len(reactive)/len(filtered_clon)*100:.1f}%" if len(filtered_clon) else "N/A")
    c4.metric("Unique Patients w/ Reactive Clones",
              filtered_clon[filtered_clon["is_tumour_reactive"]]["patient_id"].nunique())

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Clone frequency distribution by TCR response class
        fig_freq = px.box(
            filtered_clon, x="tcr_response_class", y="clone_frequency",
            color="tcr_response_class",
            title="Clone Frequency by TCR Response Class",
            labels={"clone_frequency": "Clone Frequency", "tcr_response_class": "TCR Class"},
            log_y=True,
        )
        fig_freq.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_freq, use_container_width=True)

    with col2:
        # Tumour-reactive proportion by TCR class
        react_pct = (
            filtered_clon
            .groupby("tcr_response_class")["is_tumour_reactive"]
            .mean()
            .mul(100)
            .reset_index()
            .rename(columns={"is_tumour_reactive": "% Tumour-Reactive"})
        )
        fig_rpct = px.bar(
            react_pct, x="tcr_response_class", y="% Tumour-Reactive",
            title="% Tumour-Reactive Clones per TCR Response Class",
            labels={"tcr_response_class": "TCR Class"},
            color="% Tumour-Reactive", color_continuous_scale="Blues",
        )
        fig_rpct.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_rpct, use_container_width=True)

    # Clone size distribution (power-law visualization)
    st.markdown("#### Clonal Expansion — Clone Size Distribution")
    top_clones = (
        filtered_clon.nlargest(200, "clone_count")
        .sort_values("clone_count", ascending=False)
        .reset_index(drop=True)
    )
    top_clones["rank"] = top_clones.index + 1
    fig_power = px.scatter(
        top_clones, x="rank", y="clone_count",
        color="is_tumour_reactive",
        hover_data=["clonotype_id", "patient_id", "tcr_response_class"],
        title="Top 200 Clones by Size (rank–abundance, tumour-reactive highlighted)",
        labels={"rank": "Clone Rank", "clone_count": "Cell Count",
                "is_tumour_reactive": "Tumour-Reactive"},
        color_discrete_map={True: "#003366", False: "#cccccc"},
        log_y=True,
    )
    fig_power.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_power, use_container_width=True)

    # CDR3 length distribution
    st.markdown("#### CDR3 Sequence Length Distribution")
    clon_plot = filtered_clon.copy()
    clon_plot["cdr3_alpha_len"] = clon_plot["cdr3_alpha"].str.len()
    clon_plot["cdr3_beta_len"] = clon_plot["cdr3_beta"].str.len()
    col3, col4 = st.columns(2)
    with col3:
        fig_alpha = px.histogram(
            clon_plot, x="cdr3_alpha_len", color="tcr_response_class",
            nbins=15, barmode="overlay", opacity=0.7,
            title="CDR3α Length Distribution",
            labels={"cdr3_alpha_len": "CDR3α Length (aa)"},
        )
        fig_alpha.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_alpha, use_container_width=True)
    with col4:
        fig_beta = px.histogram(
            clon_plot, x="cdr3_beta_len", color="tcr_response_class",
            nbins=15, barmode="overlay", opacity=0.7,
            title="CDR3β Length Distribution",
            labels={"cdr3_beta_len": "CDR3β Length (aa)"},
        )
        fig_beta.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_beta, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — PATIENT SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Patient-Level Summary")

    patient_id = st.selectbox(
        "Select Patient",
        options=sorted(filtered_patients["patient_id"].tolist()),
    )

    pt = filtered_patients[filtered_patients["patient_id"] == patient_id].iloc[0]
    pt_neo = filtered_neo[filtered_neo["patient_id"] == patient_id]
    pt_clon = filtered_clon[filtered_clon["patient_id"] == patient_id]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### Patient Profile")
        st.markdown(f"""
| Attribute | Value |
|-----------|-------|
| **Patient ID** | `{pt['patient_id']}` |
| **Cancer Type** | {pt['cancer_type']} |
| **Age** | {pt['age']} |
| **Sex** | {pt['sex']} |
| **HLA-A** | {pt['hla_a']} |
| **HLA-B** | {pt['hla_b']} |
| **TMB** | {pt['tmb_per_mb']} mut/Mb |
| **Treatment Response** | {pt['treatment_response']} |
| **TCR Response Class** | {pt['tcr_response_class']} |
""")
        st.markdown("#### Neoantigen Summary")
        n_total = len(pt_neo)
        n_priority = len(pt_neo[pt_neo["is_priority_candidate"]])
        n_clonal = len(pt_neo[pt_neo["is_clonal"]])
        n_reactive = len(pt_clon[pt_clon["is_tumour_reactive"]])
        st.metric("Neoantigen Candidates", n_total)
        st.metric("Priority Candidates", n_priority)
        st.metric("Clonal Neoantigens", n_clonal)
        st.metric("Tumour-Reactive Clones", n_reactive)

    with col2:
        st.markdown("#### Neoantigen Candidates")
        pt_neo_display = pt_neo[[
            "neoantigen_id", "peptide_sequence", "variant_class", "hla_allele",
            "binding_affinity_nm", "immunogenicity_score", "is_clonal", "is_priority_candidate"
        ]].sort_values("immunogenicity_score", ascending=False).rename(columns={
            "neoantigen_id": "ID", "peptide_sequence": "Peptide",
            "variant_class": "Variant", "hla_allele": "HLA",
            "binding_affinity_nm": "IC50 (nM)", "immunogenicity_score": "Immuno.",
            "is_clonal": "Clonal", "is_priority_candidate": "Priority",
        })
        pt_neo_display["Immuno."] = pt_neo_display["Immuno."].round(3)
        st.dataframe(pt_neo_display, use_container_width=True, hide_index=True)

        # Radar chart for top priority neoantigen
        if n_priority > 0:
            top = pt_neo[pt_neo["is_priority_candidate"]].sort_values(
                "immunogenicity_score", ascending=False
            ).iloc[0]
            ba_norm = max(0, 1 - min(1, top["binding_affinity_nm"] / 500))
            clonal_score = 1.0 if top["is_clonal"] else 0.2
            expr_norm = min(1, top["expression_tpm"] / 100)
            categories = ["Immunogenicity", "Binding (norm)", "Clonality", "Expression (norm)"]
            values = [top["immunogenicity_score"], ba_norm, clonal_score, expr_norm]
            fig_radar = go.Figure(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                line_color="#003366",
                fillcolor="rgba(0,51,102,0.2)",
                name=top["neoantigen_id"],
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title=f"Top Priority Neoantigen: {top['neoantigen_id']}",
                margin=dict(t=60, b=10),
                height=350,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

    # TCR clonotype table
    st.markdown("#### TCR Clonotype Data")
    pt_clon_display = pt_clon[[
        "clonotype_id", "cdr3_alpha", "cdr3_beta", "clone_count",
        "clone_frequency", "is_tumour_reactive"
    ]].sort_values("clone_frequency", ascending=False).head(20).rename(columns={
        "clonotype_id": "Clonotype", "cdr3_alpha": "CDR3α", "cdr3_beta": "CDR3β",
        "clone_count": "Cells", "clone_frequency": "Frequency",
        "is_tumour_reactive": "Tumour-Reactive",
    })
    pt_clon_display["Frequency"] = pt_clon_display["Frequency"].round(4)
    st.dataframe(pt_clon_display, use_container_width=True, hide_index=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "**Clonal Neoantigen T Cell Analytics Dashboard** — "
    "POC simulating Achilles Therapeutics' PELEUS bioinformatics pipeline. "
    "All patient data is synthetic. Built with Python · Streamlit · Plotly."
)
