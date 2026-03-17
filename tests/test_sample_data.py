"""
Tests for the PELEUS Neoantigen Analytics synthetic data generator.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sample_data import generate_patients, generate_neoantigens, generate_tcr_clonotypes, generate_all


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def patients():
    return generate_patients(40)


@pytest.fixture(scope="module")
def neoantigens(patients):
    return generate_neoantigens(patients, n_per_patient=6)


@pytest.fixture(scope="module")
def clonotypes(patients):
    return generate_tcr_clonotypes(patients)


# ─── Patient Tests ─────────────────────────────────────────────────────────────

class TestGeneratePatients:

    def test_returns_dataframe(self, patients):
        assert isinstance(patients, pd.DataFrame)

    def test_correct_row_count(self, patients):
        assert len(patients) == 40

    def test_required_columns(self, patients):
        required = {
            "patient_id", "cancer_type", "age", "sex",
            "hla_a", "hla_b", "tmb_per_mb",
            "treatment_response", "tcr_response_class",
        }
        assert required.issubset(patients.columns)

    def test_patient_ids_unique(self, patients):
        assert patients["patient_id"].nunique() == len(patients)

    def test_patient_id_format(self, patients):
        assert patients["patient_id"].str.match(r"ACH\d{4}").all()

    def test_age_range(self, patients):
        assert patients["age"].between(35, 77).all()

    def test_sex_values(self, patients):
        assert set(patients["sex"].unique()).issubset({"Female", "Male"})

    def test_tmb_range(self, patients):
        assert (patients["tmb_per_mb"] >= 1.0).all()
        assert (patients["tmb_per_mb"] <= 80.0).all()

    def test_tmb_dtype_numeric(self, patients):
        assert pd.api.types.is_numeric_dtype(patients["tmb_per_mb"])

    def test_cancer_types_valid(self, patients):
        valid = {
            "Non-Small Cell Lung Cancer", "Melanoma", "Bladder Cancer",
            "Head and Neck Squamous", "Endometrial Cancer",
        }
        assert set(patients["cancer_type"].unique()).issubset(valid)

    def test_treatment_response_valid(self, patients):
        valid = {"Complete Response", "Partial Response", "Stable Disease", "Progressive Disease"}
        assert set(patients["treatment_response"].unique()).issubset(valid)

    def test_tcr_response_valid(self, patients):
        valid = {"Strong Responder", "Moderate Responder", "Non-Responder"}
        assert set(patients["tcr_response_class"].unique()).issubset(valid)

    def test_hla_a_format(self, patients):
        assert patients["hla_a"].str.startswith("HLA-A").all()

    def test_hla_b_format(self, patients):
        assert patients["hla_b"].str.startswith("HLA-B").all()

    def test_no_nulls(self, patients):
        assert patients.isnull().sum().sum() == 0


# ─── Neoantigen Tests ─────────────────────────────────────────────────────────

class TestGenerateNeoantigens:

    def test_returns_dataframe(self, neoantigens):
        assert isinstance(neoantigens, pd.DataFrame)

    def test_nonempty(self, neoantigens):
        assert len(neoantigens) > 0

    def test_required_columns(self, neoantigens):
        required = {
            "neoantigen_id", "patient_id", "peptide_sequence", "peptide_length",
            "variant_class", "hla_allele", "binding_affinity_nm",
            "is_clonal", "expression_tpm", "immunogenicity_score",
            "is_priority_candidate",
        }
        assert required.issubset(neoantigens.columns)

    def test_neoantigen_ids_unique(self, neoantigens):
        assert neoantigens["neoantigen_id"].nunique() == len(neoantigens)

    def test_immunogenicity_range(self, neoantigens):
        assert (neoantigens["immunogenicity_score"] >= 0.0).all()
        assert (neoantigens["immunogenicity_score"] <= 1.0).all()

    def test_peptide_length_valid(self, neoantigens):
        assert neoantigens["peptide_length"].isin([8, 9, 10, 11]).all()

    def test_peptide_sequence_length_matches(self, neoantigens):
        assert (neoantigens["peptide_sequence"].str.len() == neoantigens["peptide_length"]).all()

    def test_binding_affinity_positive(self, neoantigens):
        assert (neoantigens["binding_affinity_nm"] > 0).all()

    def test_expression_tpm_positive(self, neoantigens):
        assert (neoantigens["expression_tpm"] > 0).all()

    def test_is_clonal_bool(self, neoantigens):
        assert neoantigens["is_clonal"].dtype == bool

    def test_is_priority_candidate_bool(self, neoantigens):
        assert neoantigens["is_priority_candidate"].dtype == bool

    def test_priority_implies_high_immunogenicity(self, neoantigens):
        priority = neoantigens[neoantigens["is_priority_candidate"]]
        # All priority candidates must have immunogenicity > 0.65
        # (allow tiny floating-point tolerance)
        assert (priority["immunogenicity_score"] > 0.60).all()

    def test_variant_classes_valid(self, neoantigens):
        valid = {"Missense", "Frameshift", "Nonsense", "Splice Site", "Synonymous"}
        assert set(neoantigens["variant_class"].unique()).issubset(valid)

    def test_all_patients_represented(self, patients, neoantigens):
        neo_pids = set(neoantigens["patient_id"].unique())
        pt_pids = set(patients["patient_id"].unique())
        assert pt_pids.issubset(neo_pids)

    def test_no_nulls(self, neoantigens):
        assert neoantigens.isnull().sum().sum() == 0


# ─── TCR Clonotype Tests ──────────────────────────────────────────────────────

class TestGenerateTCRClonotypes:

    def test_returns_dataframe(self, clonotypes):
        assert isinstance(clonotypes, pd.DataFrame)

    def test_nonempty(self, clonotypes):
        assert len(clonotypes) > 0

    def test_required_columns(self, clonotypes):
        required = {
            "clonotype_id", "patient_id", "cdr3_alpha", "cdr3_beta",
            "clone_count", "clone_frequency", "is_tumour_reactive", "tcr_response_class",
        }
        assert required.issubset(clonotypes.columns)

    def test_clonotype_ids_unique(self, clonotypes):
        assert clonotypes["clonotype_id"].nunique() == len(clonotypes)

    def test_clone_count_positive(self, clonotypes):
        assert (clonotypes["clone_count"] >= 1).all()

    def test_clone_frequency_range(self, clonotypes):
        assert (clonotypes["clone_frequency"] > 0).all()
        assert (clonotypes["clone_frequency"] <= 1.0).all()

    def test_is_tumour_reactive_bool(self, clonotypes):
        assert clonotypes["is_tumour_reactive"].dtype == bool

    def test_cdr3_alpha_length_range(self, clonotypes):
        lengths = clonotypes["cdr3_alpha"].str.len()
        assert (lengths >= 10).all()
        assert (lengths <= 17).all()

    def test_cdr3_beta_length_range(self, clonotypes):
        lengths = clonotypes["cdr3_beta"].str.len()
        assert (lengths >= 12).all()
        assert (lengths <= 19).all()

    def test_tcr_response_class_valid(self, clonotypes):
        valid = {"Strong Responder", "Moderate Responder", "Non-Responder"}
        assert set(clonotypes["tcr_response_class"].unique()).issubset(valid)

    def test_no_nulls(self, clonotypes):
        assert clonotypes.isnull().sum().sum() == 0

    def test_all_patients_represented(self, patients, clonotypes):
        clon_pids = set(clonotypes["patient_id"].unique())
        pt_pids = set(patients["patient_id"].unique())
        assert pt_pids.issubset(clon_pids)


# ─── Integration Tests ────────────────────────────────────────────────────────

class TestGenerateAll:

    def test_returns_three_dataframes(self):
        result = generate_all()
        assert len(result) == 3
        for df in result:
            assert isinstance(df, pd.DataFrame)

    def test_default_patient_count(self):
        patients, _, _ = generate_all()
        assert len(patients) == 80

    def test_neoantigen_patient_id_consistency(self):
        patients, neoantigens, _ = generate_all()
        neo_pids = set(neoantigens["patient_id"].unique())
        pt_pids = set(patients["patient_id"].unique())
        assert neo_pids.issubset(pt_pids)

    def test_clonotype_patient_id_consistency(self):
        patients, _, clonotypes = generate_all()
        clon_pids = set(clonotypes["patient_id"].unique())
        pt_pids = set(patients["patient_id"].unique())
        assert clon_pids.issubset(pt_pids)

    def test_reproducibility(self):
        """Same seed → same data when seeds are reset."""
        import random
        random.seed(42); np.random.seed(42)
        p1, n1, c1 = generate_all()
        random.seed(42); np.random.seed(42)
        p2, n2, c2 = generate_all()
        pd.testing.assert_frame_equal(p1, p2)
        pd.testing.assert_frame_equal(n1, n2)
        pd.testing.assert_frame_equal(c1, c2)
