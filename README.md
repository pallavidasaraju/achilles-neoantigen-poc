# Clonal Neoantigen T Cell Analytics Dashboard

An interactive Streamlit dashboard simulating Achilles Therapeutics' **PELEUS-inspired** personalised cancer immunotherapy pipeline.

## Overview

This proof-of-concept demonstrates end-to-end data science workflow for clonal neoantigen discovery and personalised T cell therapy candidate ranking — directly aligned with Achilles Therapeutics' PELEUS bioinformatics platform.

## Features

| Module | Description |
|--------|-------------|
| **Cohort Overview** | Patient demographics, TMB distribution, treatment response rates, HLA allele prevalence |
| **Neoantigen Prioritisation** | Immunogenicity scoring, clonal vs sub-clonal classification, priority candidate ranking |
| **Binding Affinity Analysis** | HLA binding affinity (IC50) filtering, peptide length analysis, per-allele binding profiles |
| **TCR Clonotype Profiling** | Single-cell clone expansion analysis, tumour-reactive clone identification, CDR3 length distribution |
| **Patient Summary** | Per-patient deep-dive with neoantigen radar chart and clonotype table |

## Synthetic Data Pipeline

```
generate_patients()     → 80 patients (HLA typing, TMB, treatment response, TCR class)
generate_neoantigens()  → ~640 candidates (binding affinity, immunogenicity, clonality, expression)
generate_tcr_clonotypes() → ~5,600 clonotypes (CDR3 sequences, clone frequency, tumour reactivity)
```

**Immunogenicity score** is computed as a weighted combination of:
- Binding affinity (40% weight, lower IC50 = higher score)
- Clonality (35% weight, clonal = higher score)
- Gene expression TPM (25% weight)

**Priority candidate** criteria: immunogenicity > 0.65 AND clonal AND IC50 < 500 nM

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Tech Stack

- **Python:** Pandas, NumPy, Streamlit, Plotly
- **Domain:** Cancer Immunotherapy, Neoantigen Analysis, TCR Clonotype Profiling
- **Pipeline:** PELEUS-style clonal neoantigen discovery for personalised T cell therapy

## Relevance to Achilles Therapeutics

This dashboard demonstrates competency in:
- Single-cell TCR clonotype data analysis
- Neoantigen binding affinity scoring and prioritisation
- Clonal vs sub-clonal variant classification (core PELEUS concept)
- Translational science reporting — complex omics data into actionable clinical insights
- Reproducible Python-based bioinformatics pipeline development

---
*Built as a portfolio POC for the Data Scientist role at Achilles Therapeutics.*
