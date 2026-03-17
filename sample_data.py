"""
Synthetic data generator for Clonal Neoantigen T Cell Analytics Dashboard.
Simulates the PELEUS-inspired pipeline for personalised cancer immunotherapy:
tumour mutation burden, HLA typing, neoantigen scoring, and TCR clonotype analysis.
"""
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

# ─── Constants ──────────────────────────────────────────────────────────────

# Common HLA-A alleles for neoantigen presentation
HLA_A_ALLELES = ["HLA-A*02:01", "HLA-A*01:01", "HLA-A*03:01", "HLA-A*24:02",
                 "HLA-A*11:01", "HLA-A*68:01", "HLA-A*26:01", "HLA-A*33:01"]
HLA_B_ALLELES = ["HLA-B*07:02", "HLA-B*08:01", "HLA-B*15:01", "HLA-B*44:02",
                 "HLA-B*40:01", "HLA-B*35:01", "HLA-B*51:01", "HLA-B*57:01"]

# Cancer types in clinical trial
CANCER_TYPES = ["Non-Small Cell Lung Cancer", "Melanoma", "Bladder Cancer",
                "Head and Neck Squamous", "Endometrial Cancer"]

# Variant classifications
VARIANT_CLASSES = ["Missense", "Frameshift", "Nonsense", "Splice Site", "Synonymous"]

# T cell response categories
TCR_RESPONSE = ["Strong Responder", "Moderate Responder", "Non-Responder"]

# Amino acids for synthetic peptide generation
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def generate_patients(n: int = 80) -> pd.DataFrame:
    """Synthetic patient cohort enrolled in PELEUS-based clinical trial."""
    patient_ids = [f"ACH{str(i).zfill(4)}" for i in range(1, n + 1)]
    cancer_types = np.random.choice(CANCER_TYPES, size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    ages = np.random.randint(35, 78, size=n)
    sexes = np.random.choice(["Female", "Male"], size=n, p=[0.45, 0.55])
    hla_a = np.random.choice(HLA_A_ALLELES, size=n)
    hla_b = np.random.choice(HLA_B_ALLELES, size=n)
    # Tumour Mutation Burden (TMB) - mutations per Mb
    tmb = np.round(np.random.lognormal(mean=2.0, sigma=0.8, size=n), 1)
    tmb = np.clip(tmb, 1.0, 80.0)
    # Treatment response
    responses = np.random.choice(["Complete Response", "Partial Response",
                                   "Stable Disease", "Progressive Disease"],
                                  size=n, p=[0.15, 0.30, 0.30, 0.25])
    tcr_response = np.random.choice(TCR_RESPONSE, size=n, p=[0.35, 0.40, 0.25])

    return pd.DataFrame({
        "patient_id": patient_ids,
        "cancer_type": cancer_types,
        "age": ages,
        "sex": sexes,
        "hla_a": hla_a,
        "hla_b": hla_b,
        "tmb_per_mb": tmb,
        "treatment_response": responses,
        "tcr_response_class": tcr_response,
    })


def _random_peptide(length: int = 9) -> str:
    return "".join(random.choices(AMINO_ACIDS, k=length))


def generate_neoantigens(patients_df: pd.DataFrame, n_per_patient: int = 8) -> pd.DataFrame:
    """Generate synthetic neoantigen candidates per patient."""
    records = []
    for _, patient in patients_df.iterrows():
        pid = patient["patient_id"]
        n_candidates = np.random.randint(3, n_per_patient + 5)
        for i in range(n_candidates):
            pep_len = np.random.choice([8, 9, 10, 11], p=[0.15, 0.50, 0.25, 0.10])
            peptide = _random_peptide(pep_len)
            variant_class = np.random.choice(
                VARIANT_CLASSES, p=[0.55, 0.15, 0.10, 0.10, 0.10]
            )
            # Binding affinity (nM) — lower = better binding
            if variant_class in ("Missense", "Frameshift", "Nonsense"):
                binding_affinity = round(np.random.lognormal(3.5, 1.2), 1)
            else:
                binding_affinity = round(np.random.lognormal(5.0, 1.0), 1)

            # Clonality: clonal (present in all tumour cells) vs sub-clonal
            clonal = np.random.choice([True, False], p=[0.40, 0.60])
            # Expression (TPM)
            expression_tpm = round(np.random.lognormal(3.0, 1.5), 2)
            # Immunogenicity score (0–1): higher = more likely to elicit T cell response
            immunogenicity = round(
                min(1.0, max(0.0,
                    0.40 * (1 - min(1, binding_affinity / 500)) +
                    0.35 * (1 if clonal else 0.2) +
                    0.25 * min(1, expression_tpm / 100)
                + np.random.normal(0, 0.05))), 3
            )
            records.append({
                "neoantigen_id": f"{pid}-NEO{str(i+1).zfill(3)}",
                "patient_id": pid,
                "peptide_sequence": peptide,
                "peptide_length": pep_len,
                "variant_class": variant_class,
                "hla_allele": patient["hla_a"] if np.random.random() > 0.4 else patient["hla_b"],
                "binding_affinity_nm": binding_affinity,
                "is_clonal": clonal,
                "expression_tpm": expression_tpm,
                "immunogenicity_score": immunogenicity,
                "is_priority_candidate": immunogenicity > 0.65 and clonal and binding_affinity < 500,
            })
    return pd.DataFrame(records)


def generate_tcr_clonotypes(patients_df: pd.DataFrame) -> pd.DataFrame:
    """Single-cell TCR clonotype data from tumour-infiltrating lymphocytes."""
    records = []
    for _, patient in patients_df.iterrows():
        pid = patient["patient_id"]
        # Number of unique clonotypes
        n_clones = np.random.randint(20, 120)
        total_cells = np.random.randint(500, 3000)
        for j in range(n_clones):
            # Clone size follows power law (a few dominant clones)
            clone_freq = np.random.power(0.3)
            clone_cells = max(1, int(clone_freq * total_cells / n_clones * 3))
            # CDR3 sequences (synthetic)
            cdr3_alpha = _random_peptide(np.random.randint(10, 18))
            cdr3_beta = _random_peptide(np.random.randint(12, 20))
            # Tumour reactive flag (more likely in strong responders)
            reactive_prob = 0.40 if patient["tcr_response_class"] == "Strong Responder" else \
                            0.20 if patient["tcr_response_class"] == "Moderate Responder" else 0.05
            tumour_reactive = np.random.random() < reactive_prob
            records.append({
                "clonotype_id": f"{pid}-CLN{str(j+1).zfill(4)}",
                "patient_id": pid,
                "cdr3_alpha": cdr3_alpha,
                "cdr3_beta": cdr3_beta,
                "clone_count": clone_cells,
                "clone_frequency": round(clone_cells / total_cells, 4),
                "is_tumour_reactive": tumour_reactive,
                "tcr_response_class": patient["tcr_response_class"],
            })
    return pd.DataFrame(records)


def generate_all():
    patients = generate_patients(80)
    neoantigens = generate_neoantigens(patients, n_per_patient=8)
    clonotypes = generate_tcr_clonotypes(patients)
    return patients, neoantigens, clonotypes


if __name__ == "__main__":
    patients, neoantigens, clonotypes = generate_all()
    patients.to_csv("patients.csv", index=False)
    neoantigens.to_csv("neoantigens.csv", index=False)
    clonotypes.to_csv("tcr_clonotypes.csv", index=False)
    print(f"Generated: {len(patients)} patients, {len(neoantigens)} neoantigens, {len(clonotypes)} TCR clonotypes")
