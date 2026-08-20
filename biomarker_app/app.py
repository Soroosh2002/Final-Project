import warnings
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import mygene
import numpy as np
import pandas as pd
import streamlit as st

from imblearn.under_sampling import NeighbourhoodCleaningRule
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="Biomarker Relationship Finder",
    layout="wide"
)

st.title("Biomarker Relationship Finder")

st.write(
    "Upload a gene-expression CSV file containing a label column. "
    "Label 1 represents Tumor and label 0 represents Normal."
)


@st.cache_data(show_spinner=False)
def read_csv_file(uploaded_file):
    return pd.read_csv(uploaded_file)


@st.cache_data(show_spinner=False)
def map_ensembl_to_symbols(gene_ids):

    known_genes = {
        "ENSG00000034971": {
            "symbol": "MYOC",
            "name": "myocilin"
        },
        "ENSG00000197465": {
            "symbol": "GYPE",
            "name": "glycophorin E"
        },
        "ENSG00000183010": {
            "symbol": "PYCR1",
            "name": "pyrroline-5-carboxylate reductase 1"
        },
        "ENSG00000135604": {
            "symbol": "STX11",
            "name": "syntaxin 11"
        },
        "ENSG00000206177": {
            "symbol": "HBM",
            "name": "hemoglobin subunit mu"
        }
    }

    output = {}
    unresolved_genes = []

    for gene in gene_ids:
        original_gene = str(gene)
        cleaned_gene = original_gene.split(".")[0]

        if cleaned_gene in known_genes:
            output[original_gene] = known_genes[cleaned_gene]
        else:
            unresolved_genes.append(
                (original_gene, cleaned_gene)
            )

    if unresolved_genes:
        try:
            mg = mygene.MyGeneInfo()

            cleaned_ids = [
                cleaned_gene
                for _, cleaned_gene in unresolved_genes
            ]

            results = mg.querymany(
                cleaned_ids,
                scopes="ensembl.gene",
                fields="symbol,name",
                species="human",
                verbose=False
            )

            api_results = {}

            for item in results:
                query = item.get("query")

                if query not in api_results:
                    api_results[query] = item

            for original_gene, cleaned_gene in unresolved_genes:

                item = api_results.get(
                    cleaned_gene,
                    {}
                )

                if item.get("notfound"):
                    output[original_gene] = {
                        "symbol": original_gene,
                        "name": "Name not found"
                    }
                else:
                    output[original_gene] = {
                        "symbol": item.get(
                            "symbol",
                            original_gene
                        ),
                        "name": item.get(
                            "name",
                            "Name not found"
                        )
                    }

        except Exception:
            for original_gene, _ in unresolved_genes:
                output[original_gene] = {
                    "symbol": original_gene,
                    "name": "Name lookup failed"
                }

    return output


def extract_sample_ids(dataframe):

    unnamed_columns = [
        column
        for column in dataframe.columns
        if str(column).lower().startswith("unnamed")
    ]

    if unnamed_columns:
        sample_column = unnamed_columns[0]

        sample_ids = (
            dataframe[sample_column]
            .astype(str)
            .reset_index(drop=True)
        )

        dataframe = dataframe.drop(
            columns=unnamed_columns
        )

        return dataframe, sample_ids

    non_numeric_columns = [
        column
        for column in dataframe.columns
        if column != "label"
        and not pd.api.types.is_numeric_dtype(
            dataframe[column]
        )
    ]

    if non_numeric_columns:
        sample_column = non_numeric_columns[0]

        sample_ids = (
            dataframe[sample_column]
            .astype(str)
            .reset_index(drop=True)
        )

        dataframe = dataframe.drop(
            columns=[sample_column]
        )

        return dataframe, sample_ids

    sample_ids = pd.Series(
        [
            f"Sample_{index}"
            for index in range(len(dataframe))
        ]
    )

    return dataframe, sample_ids


def extract_patient_ids(sample_ids):

    patient_ids = []

    for sample_id in sample_ids.astype(str):
        parts = sample_id.split("-")

        if (
            len(parts) >= 3
            and parts[0].upper() == "TCGA"
        ):
            patient_ids.append(
                "-".join(parts[:3])
            )
        else:
            patient_ids.append(sample_id)

    return pd.Series(patient_ids)


def create_balanced_patient_test(
    sample_ids,
    patient_ids,
    labels,
    desired_per_class,
    normal_seed,
    tumor_seed
):

    metadata = pd.DataFrame({
        "sample": sample_ids.values,
        "patient": patient_ids.values,
        "label": labels.values
    })

    normal_representatives = (
        metadata[metadata["label"] == 0]
        .drop_duplicates("patient")
    )

    tumor_representatives = (
        metadata[metadata["label"] == 1]
        .drop_duplicates("patient")
    )

    maximum_possible = min(
        len(normal_representatives) - 2,
        len(tumor_representatives) - 2
    )

    if maximum_possible < 1:
        raise ValueError(
            "Not enough independent patients are available in both classes."
        )

    number_per_class = min(
        desired_per_class,
        maximum_possible
    )

    normal_test = normal_representatives.sample(
        n=number_per_class,
        random_state=normal_seed
    )

    tumor_test = tumor_representatives.sample(
        n=number_per_class,
        random_state=tumor_seed
    )

    test_information = pd.concat(
        [normal_test, tumor_test],
        ignore_index=True
    )

    return (
        test_information["sample"].tolist(),
        test_information["patient"].tolist()
    )


def rank_biomarkers_inside_training(
    X_train,
    y_train,
    patient_ids_train,
    number_of_final_genes,
    outer_repeat,
    inner_repeats=5
):

    gene_counts = Counter()
    gene_coefficient_sum = defaultdict(float)

    sample_ids = pd.Series(
        X_train.index.astype(str)
    )

    patient_ids_train = pd.Series(
        patient_ids_train.values
    )

    y_train_reset = pd.Series(
        y_train.values
    )

    for inner_repeat in range(inner_repeats):

        _, inner_test_patients = (
            create_balanced_patient_test(
                sample_ids=sample_ids,
                patient_ids=patient_ids_train,
                labels=y_train_reset,
                desired_per_class=10,
                normal_seed=(
                    3000
                    + outer_repeat * 100
                    + inner_repeat
                ),
                tumor_seed=(
                    4000
                    + outer_repeat * 100
                    + inner_repeat
                )
            )
        )

        inner_train_mask = (
            ~patient_ids_train.isin(
                inner_test_patients
            )
        ).to_numpy()

        X_inner_train = X_train.iloc[
            inner_train_mask
        ].copy()

        y_inner_train = y_train.iloc[
            inner_train_mask
        ].copy()

        X_inner_log = np.log2(
            X_inner_train.clip(lower=0) + 1
        )

        variance_selector = VarianceThreshold(
            threshold=0
        )

        X_inner_variance = (
            variance_selector.fit_transform(
                X_inner_log
            )
        )

        genes_after_variance = (
            X_inner_train.columns[
                variance_selector.get_support()
            ]
        )

        if X_inner_variance.shape[1] == 0:
            continue

        number_of_initial_genes = min(
            100,
            X_inner_variance.shape[1]
        )

        selector = SelectKBest(
            score_func=f_classif,
            k=number_of_initial_genes
        )

        X_inner_selected = (
            selector.fit_transform(
                X_inner_variance,
                y_inner_train
            )
        )

        selected_genes = (
            genes_after_variance[
                selector.get_support()
            ]
            .to_numpy()
        )

        scaler = StandardScaler()

        X_inner_scaled = scaler.fit_transform(
            X_inner_selected
        )

        ncl = NeighbourhoodCleaningRule(
            sampling_strategy="majority",
            n_neighbors=3
        )

        X_inner_ncl, y_inner_ncl = (
            ncl.fit_resample(
                X_inner_scaled,
                y_inner_train
            )
        )

        model = LogisticRegression(
            max_iter=5000,
            random_state=(
                outer_repeat * 100
                + inner_repeat
            )
        )

        model.fit(
            X_inner_ncl,
            y_inner_ncl
        )

        coefficient_table = pd.DataFrame({
            "gene": selected_genes,
            "absolute_coefficient": np.abs(
                model.coef_[0]
            )
        })

        top_fifteen = (
            coefficient_table
            .sort_values(
                "absolute_coefficient",
                ascending=False
            )
            .head(15)
        )

        for _, row in top_fifteen.iterrows():
            gene = row["gene"]

            gene_counts[gene] += 1

            gene_coefficient_sum[gene] += (
                row["absolute_coefficient"]
            )

    if not gene_counts:
        raise ValueError(
            "Biomarker ranking could not be completed."
        )

    ranking_table = pd.DataFrame({
        "gene": list(gene_counts.keys()),
        "selection_count": list(
            gene_counts.values()
        ),
        "coefficient_sum": [
            gene_coefficient_sum[gene]
            for gene in gene_counts.keys()
        ]
    })

    ranking_table = ranking_table.sort_values(
        [
            "selection_count",
            "coefficient_sum"
        ],
        ascending=[False, False]
    ).reset_index(drop=True)

    selected_genes = (
        ranking_table
        .head(number_of_final_genes)["gene"]
        .tolist()
    )

    return selected_genes


def fit_and_evaluate_outer_model(
    X_train,
    y_train,
    X_test,
    y_test,
    selected_genes,
    random_state
):

    X_train_log = np.log2(
        X_train[selected_genes].clip(
            lower=0
        ) + 1
    )

    X_test_log = np.log2(
        X_test[selected_genes].clip(
            lower=0
        ) + 1
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_log
    )

    X_test_scaled = scaler.transform(
        X_test_log
    )

    ncl = NeighbourhoodCleaningRule(
        sampling_strategy="majority",
        n_neighbors=3
    )

    X_train_ncl, y_train_ncl = (
        ncl.fit_resample(
            X_train_scaled,
            y_train
        )
    )

    model = LogisticRegression(
        max_iter=5000,
        random_state=random_state
    )

    model.fit(
        X_train_ncl,
        y_train_ncl
    )

    predictions = model.predict(
        X_test_scaled
    )

    probabilities = model.predict_proba(
        X_test_scaled
    )[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )

    metrics = {
        "accuracy": accuracy_score(
            y_test,
            predictions
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                y_test,
                predictions
            )
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

    return metrics, predictions


def fit_final_equation_model(
    X,
    y,
    selected_genes
):

    X_log = np.log2(
        X[selected_genes].clip(
            lower=0
        ) + 1
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_log
    )

    ncl = NeighbourhoodCleaningRule(
        sampling_strategy="majority",
        n_neighbors=3
    )

    X_ncl, y_ncl = ncl.fit_resample(
        X_scaled,
        y
    )

    model = LogisticRegression(
        max_iter=5000,
        random_state=42
    )

    model.fit(
        X_ncl,
        y_ncl
    )

    return model, scaler, y_ncl


uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        raw_df = read_csv_file(
            uploaded_file
        )
    except Exception as error:
        st.error(
            f"Could not read the CSV file: {error}"
        )
        st.stop()

    df, sample_ids = extract_sample_ids(
        raw_df.copy()
    )

    df = df.reset_index(drop=True)
    sample_ids = sample_ids.reset_index(
        drop=True
    )

    if "label" not in df.columns:
        st.error(
            "The CSV file must contain a column named label."
        )
        st.stop()

    feature_columns = [
        column
        for column in df.columns
        if column != "label"
        and pd.api.types.is_numeric_dtype(
            df[column]
        )
    ]

    if len(feature_columns) < 2:
        st.error(
            "The dataset must contain at least two numeric gene columns."
        )
        st.stop()

    labels = sorted(
        df["label"]
        .dropna()
        .unique()
        .tolist()
    )

    if set(labels) != {0, 1}:
        st.error(
            "The label column must contain only 0 and 1."
        )
        st.stop()

    st.subheader("Dataset preview")

    st.write(
        f"Total samples: {raw_df.shape[0]} | "
        f"Total columns: {raw_df.shape[1]}"
    )

    st.dataframe(
        raw_df.head(5),
        use_container_width=True
    )

    number_of_genes = st.slider(
        "Number of final biomarkers",
        min_value=2,
        max_value=min(
            10,
            len(feature_columns)
        ),
        value=min(
            4,
            len(feature_columns)
        )
    )

    st.info(
        "The analysis uses 10 patient-aware outer repetitions "
        "and 5 inner repetitions for biomarker selection. "
        "Processing may take several minutes."
    )

    if st.button("Run analysis"):

        with st.spinner(
            "Running nested validation and selecting biomarkers..."
        ):

            analysis_df = df[
                feature_columns + ["label"]
            ].replace(
                [np.inf, -np.inf],
                np.nan
            )

            valid_mask = (
                analysis_df.notna().all(
                    axis=1
                )
            )

            analysis_df = analysis_df.loc[
                valid_mask
            ].reset_index(drop=True)

            valid_sample_ids = (
                sample_ids.loc[
                    valid_mask
                ]
                .reset_index(drop=True)
            )

            X = analysis_df[
                feature_columns
            ].copy()

            y = (
                analysis_df["label"]
                .astype(int)
                .copy()
            )

            X.index = valid_sample_ids.values
            y.index = valid_sample_ids.values

            patient_ids = extract_patient_ids(
                valid_sample_ids
            )

            patient_ids.index = (
                valid_sample_ids.values
            )

            if (X < 0).any().any():
                st.error(
                    "Negative expression values were found. "
                    "The current version expects non-negative TPM-like values."
                )
                st.stop()

            if y.value_counts().min() < 10:
                st.error(
                    "Each class must contain at least 10 samples."
                )
                st.stop()

            outer_repeats = 10

            outer_results = []
            outer_panels = []
            all_true = []
            all_predictions = []

            progress_bar = st.progress(0)
            status_text = st.empty()

            for outer_repeat in range(
                outer_repeats
            ):

                status_text.write(
                    f"Outer repetition "
                    f"{outer_repeat + 1} "
                    f"of {outer_repeats}"
                )

                test_samples, test_patients = (
                    create_balanced_patient_test(
                        sample_ids=pd.Series(
                            X.index
                        ),
                        patient_ids=pd.Series(
                            patient_ids.values
                        ),
                        labels=pd.Series(
                            y.values
                        ),
                        desired_per_class=20,
                        normal_seed=(
                            1000
                            + outer_repeat
                        ),
                        tumor_seed=(
                            2000
                            + outer_repeat
                        )
                    )
                )

                train_mask = (
                    ~patient_ids.isin(
                        test_patients
                    )
                )

                test_mask = X.index.isin(
                    test_samples
                )

                X_outer_train = X.loc[
                    train_mask.values
                ].copy()

                y_outer_train = y.loc[
                    train_mask.values
                ].copy()

                X_outer_test = X.loc[
                    test_mask
                ].copy()

                y_outer_test = y.loc[
                    test_mask
                ].copy()

                outer_patient_ids_train = (
                    patient_ids.loc[
                        X_outer_train.index
                    ]
                )

                selected_genes = (
                    rank_biomarkers_inside_training(
                        X_train=X_outer_train,
                        y_train=y_outer_train,
                        patient_ids_train=(
                            outer_patient_ids_train
                        ),
                        number_of_final_genes=(
                            number_of_genes
                        ),
                        outer_repeat=(
                            outer_repeat
                        ),
                        inner_repeats=5
                    )
                )

                metrics, predictions = (
                    fit_and_evaluate_outer_model(
                        X_train=X_outer_train,
                        y_train=y_outer_train,
                        X_test=X_outer_test,
                        y_test=y_outer_test,
                        selected_genes=(
                            selected_genes
                        ),
                        random_state=(
                            outer_repeat
                        )
                    )
                )

                metrics["repeat"] = (
                    outer_repeat + 1
                )

                outer_results.append(
                    metrics
                )

                outer_panels.append(
                    selected_genes
                )

                all_true.extend(
                    y_outer_test.tolist()
                )

                all_predictions.extend(
                    predictions.tolist()
                )

                progress_bar.progress(
                    (
                        outer_repeat + 1
                    ) / outer_repeats
                )

            status_text.empty()
            progress_bar.empty()

            outer_results_df = pd.DataFrame(
                outer_results
            )

            gene_frequency = Counter(
                gene
                for panel in outer_panels
                for gene in panel
            )

            gene_rank_score = defaultdict(
                float
            )

            for panel in outer_panels:
                for rank, gene in enumerate(
                    panel
                ):
                    gene_rank_score[gene] += (
                        number_of_genes
                        - rank
                    )

            final_ranking_df = pd.DataFrame({
                "gene": list(
                    gene_frequency.keys()
                ),
                "selection_count": [
                    gene_frequency[gene]
                    for gene in gene_frequency
                ],
                "rank_score": [
                    gene_rank_score[gene]
                    for gene in gene_frequency
                ]
            })

            final_ranking_df = (
                final_ranking_df
                .sort_values(
                    [
                        "selection_count",
                        "rank_score"
                    ],
                    ascending=[
                        False,
                        False
                    ]
                )
                .reset_index(drop=True)
            )

            final_genes = (
                final_ranking_df
                .head(
                    number_of_genes
                )["gene"]
                .tolist()
            )

            gene_information = (
                map_ensembl_to_symbols(
                    final_genes
                )
            )

            final_model, final_scaler, y_final_ncl = (
                fit_final_equation_model(
                    X=X,
                    y=y,
                    selected_genes=(
                        final_genes
                    )
                )
            )

            gene_symbols = [
                gene_information[gene][
                    "symbol"
                ]
                for gene in final_genes
            ]

            gene_names = [
                gene_information[gene][
                    "name"
                ]
                for gene in final_genes
            ]

            result_df = pd.DataFrame({
                "Ensembl ID": final_genes,
                "Gene Symbol": gene_symbols,
                "Gene Name": gene_names,
                "Selection Count": [
                    gene_frequency[gene]
                    for gene in final_genes
                ],
                "Stability (%)": [
                    gene_frequency[gene]
                    / outer_repeats
                    * 100
                    for gene in final_genes
                ],
                "Coefficient": (
                    final_model.coef_[0]
                ),
                "Mean log2(TPM+1)": (
                    final_scaler.mean_
                ),
                "Standard Deviation": (
                    final_scaler.scale_
                )
            })

            aggregate_confusion = (
                confusion_matrix(
                    all_true,
                    all_predictions,
                    labels=[0, 1]
                )
            )

            tn_total, fp_total, fn_total, tp_total = (
                aggregate_confusion.ravel()
            )

            summary_df = pd.DataFrame({
                "Metric": [
                    "Accuracy (%)",
                    "Balanced Accuracy (%)",
                    "Sensitivity (%)",
                    "Specificity (%)",
                    "ROC-AUC (%)"
                ],
                "Mean": [
                    outer_results_df[
                        "accuracy"
                    ].mean() * 100,
                    outer_results_df[
                        "balanced_accuracy"
                    ].mean() * 100,
                    outer_results_df[
                        "sensitivity"
                    ].mean() * 100,
                    outer_results_df[
                        "specificity"
                    ].mean() * 100,
                    outer_results_df[
                        "roc_auc"
                    ].mean() * 100
                ],
                "Standard Deviation": [
                    outer_results_df[
                        "accuracy"
                    ].std() * 100,
                    outer_results_df[
                        "balanced_accuracy"
                    ].std() * 100,
                    outer_results_df[
                        "sensitivity"
                    ].std() * 100,
                    outer_results_df[
                        "specificity"
                    ].std() * 100,
                    outer_results_df[
                        "roc_auc"
                    ].std() * 100
                ]
            })

            st.success(
                "Nested validation completed successfully."
            )

            st.subheader(
                "Dataset information"
            )

            info1, info2, info3, info4 = (
                st.columns(4)
            )

            info1.metric(
                "Total Samples",
                len(X)
            )

            info2.metric(
                "Tumor Samples",
                int((y == 1).sum())
            )

            info3.metric(
                "Normal Samples",
                int((y == 0).sum())
            )

            info4.metric(
                "Numeric Genes",
                len(feature_columns)
            )

            st.subheader(
                "Final selected biomarkers"
            )

            st.dataframe(
                result_df.round(6),
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "NCL result for final model"
            )

            ncl1, ncl2, ncl3 = (
                st.columns(3)
            )

            ncl1.metric(
                "Samples Before NCL",
                len(y)
            )

            ncl2.metric(
                "Samples After NCL",
                len(y_final_ncl)
            )

            ncl3.metric(
                "Removed Samples",
                len(y)
                - len(y_final_ncl)
            )

            intercept = (
                final_model.intercept_[0]
            )

            equation_parts = [
                f"{intercept:.6f}"
            ]

            for gene_symbol, coefficient in zip(
                gene_symbols,
                final_model.coef_[0]
            ):
                sign = (
                    "+"
                    if coefficient >= 0
                    else "-"
                )

                equation_parts.append(
                    f"{sign} "
                    f"{abs(coefficient):.6f} "
                    f"× X_{gene_symbol}"
                )

            score_equation = (
                "Score = "
                + " ".join(equation_parts)
            )

            st.subheader(
                "Biomarker relationship"
            )

            st.code(score_equation)

            st.latex(
                r"P(\mathrm{Tumor})="
                r"\frac{1}{1+e^{-\mathrm{Score}}}"
            )

            st.write(
                "P(Tumor) ≥ 0.5 → Tumor"
            )

            st.write(
                "P(Tumor) < 0.5 → Normal"
            )

            st.subheader(
                "Standardization equations"
            )

            for (
                gene_symbol,
                mean,
                standard_deviation
            ) in zip(
                gene_symbols,
                final_scaler.mean_,
                final_scaler.scale_
            ):
                st.latex(
                    rf"X_{{{gene_symbol}}}="
                    rf"\frac{{"
                    rf"\log_2("
                    rf"TPM_{{{gene_symbol}}}+1"
                    rf")-{mean:.6f}"
                    rf"}}"
                    rf"{{"
                    rf"{standard_deviation:.6f}"
                    rf"}}"
                )

            st.subheader(
                "Nested validation performance"
            )

            (
                metric1,
                metric2,
                metric3,
                metric4,
                metric5
            ) = st.columns(5)

            metric1.metric(
                "Accuracy",
                f"{outer_results_df['accuracy'].mean() * 100:.2f}%",
                f"SD {outer_results_df['accuracy'].std() * 100:.2f}"
            )

            metric2.metric(
                "Balanced Accuracy",
                f"{outer_results_df['balanced_accuracy'].mean() * 100:.2f}%",
                f"SD {outer_results_df['balanced_accuracy'].std() * 100:.2f}"
            )

            metric3.metric(
                "Sensitivity",
                f"{outer_results_df['sensitivity'].mean() * 100:.2f}%",
                f"SD {outer_results_df['sensitivity'].std() * 100:.2f}"
            )

            metric4.metric(
                "Specificity",
                f"{outer_results_df['specificity'].mean() * 100:.2f}%",
                f"SD {outer_results_df['specificity'].std() * 100:.2f}"
            )

            metric5.metric(
                "ROC-AUC",
                f"{outer_results_df['roc_auc'].mean() * 100:.2f}%",
                f"SD {outer_results_df['roc_auc'].std() * 100:.2f}"
            )

            st.dataframe(
                summary_df.round(3),
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Biomarker coefficients"
            )

            fig_coefficients, ax_coefficients = (
                plt.subplots(
                    figsize=(6.5, 3.8)
                )
            )

            ax_coefficients.bar(
                result_df["Gene Symbol"],
                result_df["Coefficient"]
            )

            ax_coefficients.axhline(
                0,
                linewidth=1
            )

            ax_coefficients.set_xlabel(
                "Biomarker"
            )

            ax_coefficients.set_ylabel(
                "Coefficient"
            )

            ax_coefficients.set_title(
                "Biomarker coefficients"
            )

            plt.xticks(
                rotation=30,
                ha="right",
                fontsize=8
            )

            plt.yticks(
                fontsize=8
            )

            plt.tight_layout()

            st.pyplot(
                fig_coefficients,
                use_container_width=False
            )

            plt.close(
                fig_coefficients
            )

            st.subheader(
                "Aggregate confusion matrix"
            )

            confusion_dataframe = (
                pd.DataFrame(
                    aggregate_confusion,
                    index=[
                        "Actual Normal",
                        "Actual Tumor"
                    ],
                    columns=[
                        "Predicted Normal",
                        "Predicted Tumor"
                    ]
                )
            )

            table_column, chart_column = (
                st.columns(2)
            )

            with table_column:
                st.dataframe(
                    confusion_dataframe,
                    use_container_width=True
                )

                st.write(
                    f"TN: {tn_total}"
                )

                st.write(
                    f"FP: {fp_total}"
                )

                st.write(
                    f"FN: {fn_total}"
                )

                st.write(
                    f"TP: {tp_total}"
                )

            with chart_column:
                fig_confusion, ax_confusion = (
                    plt.subplots(
                        figsize=(4, 3.5)
                    )
                )

                image = ax_confusion.imshow(
                    aggregate_confusion
                )

                ax_confusion.set_xticks(
                    [0, 1]
                )

                ax_confusion.set_yticks(
                    [0, 1]
                )

                ax_confusion.set_xticklabels(
                    ["Normal", "Tumor"]
                )

                ax_confusion.set_yticklabels(
                    ["Normal", "Tumor"]
                )

                ax_confusion.set_xlabel(
                    "Predicted Label"
                )

                ax_confusion.set_ylabel(
                    "Actual Label"
                )

                ax_confusion.set_title(
                    "Confusion Matrix"
                )

                for row in range(2):
                    for column in range(2):
                        ax_confusion.text(
                            column,
                            row,
                            aggregate_confusion[
                                row,
                                column
                            ],
                            ha="center",
                            va="center",
                            fontsize=12
                        )

                fig_confusion.colorbar(
                    image,
                    ax=ax_confusion,
                    fraction=0.046,
                    pad=0.04
                )

                plt.tight_layout()

                st.pyplot(
                    fig_confusion,
                    use_container_width=False
                )

                plt.close(
                    fig_confusion
                )

            biomarker_csv = (
                result_df
                .to_csv(index=False)
                .encode("utf-8")
            )

            performance_csv = (
                summary_df
                .to_csv(index=False)
                .encode("utf-8")
            )

            download1, download2 = (
                st.columns(2)
            )

            with download1:
                st.download_button(
                    label=(
                        "Download biomarker results"
                    ),
                    data=biomarker_csv,
                    file_name=(
                        "biomarker_results.csv"
                    ),
                    mime="text/csv"
                )

            with download2:
                st.download_button(
                    label=(
                        "Download validation results"
                    ),
                    data=performance_csv,
                    file_name=(
                        "nested_validation_results.csv"
                    ),
                    mime="text/csv"
                )

            st.warning(
                "The displayed performance is obtained from nested, "
                "patient-aware internal validation. "
                "An independent external LUAD dataset is still required "
                "for final external validation. "
                "The aggregate confusion matrix contains predictions "
                "from repeated test sets, so some patients may appear "
                "in more than one outer repetition."
            )