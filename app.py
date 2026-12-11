"""HR Employee Attrition Classifier — Programming for Data Science Term Project.

Streamlit web application for exploring, preprocessing, and classifying employee
attrition using the IBM HR Analytics Employee Attrition & Performance dataset.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# High-DPI rendering for sharp, retina-quality figures
plt.rcParams["figure.dpi"] = 220
plt.rcParams["savefig.dpi"] = 220

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
PRIMARY_DATA_PATH = Path("data/hr_attrition.csv")
FALLBACK_DATA_PATH = Path("hr_attrition.csv")
KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"
)
NON_INFORMATIVE_COLUMNS = [
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
]

NUMERICAL_EXPLORER_FEATURES = [
    "Age",
    "MonthlyIncome",
    "DistanceFromHome",
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "NumCompaniesWorked",
]

CATEGORICAL_EXPLORER_FEATURES = [
    "OverTime",
    "BusinessTravel",
    "Department",
    "JobRole",
    "MaritalStatus",
    "JobSatisfaction",
    "WorkLifeBalance",
]

CORRELATION_FEATURES = [
    "Age",
    "MonthlyIncome",
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsWithCurrManager",
    "JobLevel",
    "DistanceFromHome",
    "PercentSalaryHike",
    "JobSatisfaction",
    "WorkLifeBalance",
]

CATEGORICAL_PREDICTOR_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

SCALING_DEMO_COLUMNS = ["MonthlyIncome", "Age", "DistanceFromHome"]

ORDINAL_LABEL_MAPS = {
    "JobSatisfaction": {
        1: "1 - Low",
        2: "2 - Medium",
        3: "3 - High",
        4: "4 - Very High",
    },
    "WorkLifeBalance": {
        1: "1 - Bad",
        2: "2 - Good",
        3: "3 - Better",
        4: "4 - Best",
    },
}

ATTRITION_PALETTE = {"No": "#2563EB", "Yes": "#EF4444"}
SCATTER_PALETTE = {"No": "#64748B", "Yes": "#EF4444"}


def inject_custom_css() -> None:
    """Apply soft slate page background and crisp white elevated card styling."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #EFF3F8;
                color: #0F172A;
            }
            .stApp h1,
            .stApp h2,
            .stApp h3 {
                color: #4C1D95 !important;
            }
            [data-testid="stHeader"] {
                background-color: rgba(239, 243, 248, 0.9);
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #FFFFFF;
                border: 1px solid #DCE3EC !important;
                border-radius: 12px !important;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
                padding: 0.4rem 0.6rem;
            }
            /* Info boxes -> Dusty / Pastel Pink with black text */
            [data-testid="stAlert"] [role="alert"]:has([data-testid="stAlertContentInfo"]),
            [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
                background-color: #FCE7F3 !important;
                border: 1px solid #F9A8D4 !important;
                color: #111827 !important;
            }
            [data-testid="stAlertContentInfo"],
            [data-testid="stAlertContentInfo"] * {
                color: #111827 !important;
            }
            /* Yellow warning boxes -> Soft Lilac */
            [data-testid="stAlert"] [role="alert"]:has([data-testid="stAlertContentWarning"]),
            [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
                background-color: #F3E8FF !important;
                border: 1px solid #D8B4FE !important;
                color: #4C1D95 !important;
            }
            [data-testid="stAlertContentWarning"],
            [data-testid="stAlertContentWarning"] * {
                color: #4C1D95 !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_light_plot_style() -> None:
    """Apply a clean light-theme Matplotlib/Seaborn style with retina DPI and dark text."""
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.dpi": 220,
            "savefig.dpi": 220,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "axes.titlecolor": "#4C1D95",
            "text.color": "#0F172A",
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "grid.color": "#E2E8F0",
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        },
    )


# -----------------------------------------------------------------------------
# Data Loading & Helper Functions
# -----------------------------------------------------------------------------
def resolve_data_path() -> Path:
    """Resolve the dataset path, checking data/hr_attrition.csv first."""
    if PRIMARY_DATA_PATH.exists():
        return PRIMARY_DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH
    return PRIMARY_DATA_PATH


@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    """Load the IBM HR Analytics dataset from disk and cache the result."""
    return pd.read_csv(file_path)


def build_dtypes_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create a summary table of column data types, missing counts, and cardinality."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values,
        }
    )


def plot_attrition_distribution(
    counts: pd.Series, percentages: pd.Series
) -> plt.Figure:
    """Generate a clean Matplotlib/Seaborn bar chart for the target distribution."""
    apply_light_plot_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    order = ["No", "Yes"]
    plot_counts = counts.reindex(order).fillna(0).astype(int)
    plot_pcts = percentages.reindex(order).fillna(0.0)
    palette = [ATTRITION_PALETTE["No"], ATTRITION_PALETTE["Yes"]]

    bars = sns.barplot(
        x=plot_counts.index,
        y=plot_counts.values,
        hue=plot_counts.index,
        palette=palette,
        legend=False,
        ax=ax,
    )

    # Annotate each bar with exact count and percentage
    for bar, count, pct in zip(bars.patches, plot_counts.values, plot_pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(plot_counts.values) * 0.02,
            f"{count:,} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#111827",
        )

    ax.set_title("Employee Attrition Class Distribution", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Attrition", fontsize=11)
    ax.set_ylabel("Number of Employees", fontsize=11)
    ax.set_ylim(0, max(plot_counts.values) * 1.16)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_numerical_feature_comparison(df: pd.DataFrame, feature: str) -> plt.Figure:
    """Plot side-by-side Histogram + KDE and Boxplot of a numerical feature by Attrition."""
    apply_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor="#FFFFFF")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")

    # Left subplot: Histogram + KDE (density-normalized for fair imbalanced comparison)
    sns.histplot(
        data=df,
        x=feature,
        hue="Attrition",
        hue_order=["No", "Yes"],
        palette=ATTRITION_PALETTE,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.35,
        edgecolor="#FFFFFF",
        ax=axes[0],
    )
    axes[0].set_title(
        f"{feature} Distribution by Attrition (Histogram + KDE)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    axes[0].set_xlabel(feature, fontsize=10.5)
    axes[0].set_ylabel("Density", fontsize=10.5)
    sns.despine(ax=axes[0])

    # Right subplot: Boxplot comparing median, IQR, and outliers
    sns.boxplot(
        data=df,
        x="Attrition",
        y=feature,
        order=["No", "Yes"],
        hue="Attrition",
        hue_order=["No", "Yes"],
        palette=ATTRITION_PALETTE,
        dodge=False,
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    axes[1].set_title(
        f"{feature} by Attrition (Boxplot)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    axes[1].set_xlabel("Attrition", fontsize=10.5)
    axes[1].set_ylabel(feature, fontsize=10.5)
    sns.despine(ax=axes[1])

    fig.tight_layout(w_pad=2.5)
    return fig


def plot_categorical_attrition_rate(
    rate_df: pd.DataFrame, feature: str, overall_rate: float
) -> plt.Figure:
    """Plot Attrition rate (%) per category, switching to horizontal bars for long labels."""
    apply_light_plot_style()

    labels = rate_df["Category"].astype(str).tolist()
    use_horizontal = (len(labels) > 4) or any(len(lbl) > 12 for lbl in labels)

    if use_horizontal:
        fig_height = max(4.0, len(labels) * 0.52 + 1.3)
        fig, ax = plt.subplots(figsize=(8.4, fig_height), facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        bars = sns.barplot(
            data=rate_df,
            y="Category",
            x="Attrition Rate (%)",
            color="#2563EB",
            ax=ax,
        )
        max_rate = max(rate_df["Attrition Rate (%)"].max(), overall_rate, 1.0)
        ax.set_xlim(0, max_rate * 1.18)

        for bar, rate in zip(bars.patches, rate_df["Attrition Rate (%)"]):
            ax.text(
                bar.get_width() + max_rate * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{rate:.1f}%",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color="#111827",
            )

        ax.axvline(
            overall_rate,
            color="#EF4444",
            linestyle="--",
            linewidth=1.4,
            label=f"Overall Average ({overall_rate:.1f}%)",
        )
        ax.set_xlabel("Attrition Rate (%)", fontsize=10.5)
        ax.set_ylabel(feature, fontsize=10.5)
    else:
        fig, ax = plt.subplots(figsize=(8.0, 4.4), facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        bars = sns.barplot(
            data=rate_df,
            x="Category",
            y="Attrition Rate (%)",
            color="#2563EB",
            width=0.55,
            ax=ax,
        )
        max_rate = max(rate_df["Attrition Rate (%)"].max(), overall_rate, 1.0)
        ax.set_ylim(0, max_rate * 1.2)

        for bar, rate in zip(bars.patches, rate_df["Attrition Rate (%)"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_rate * 0.02,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#111827",
            )

        ax.axhline(
            overall_rate,
            color="#EF4444",
            linestyle="--",
            linewidth=1.4,
            label=f"Overall Average ({overall_rate:.1f}%)",
        )
        ax.set_xlabel(feature, fontsize=10.5)
        ax.set_ylabel("Attrition Rate (%)", fontsize=10.5)

    ax.set_title(
        f"Attrition Rate (%) by {feature}",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, loc="best")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_numerical_scatter(
    df: pd.DataFrame, x_feature: str, y_feature: str
) -> plt.Figure:
    """Plot a scatter plot of two numerical features colored by Attrition status."""
    apply_light_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    axis_labels = {
        "Age": "Age (Years)",
        "MonthlyIncome": "Monthly Income ($)",
        "DistanceFromHome": "Distance From Home (Miles)",
        "TotalWorkingYears": "Total Working Years",
        "YearsAtCompany": "Years at Company",
        "YearsSinceLastPromotion": "Years Since Last Promotion",
        "NumCompaniesWorked": "Number of Companies Worked",
    }

    # Plot 'No' first so the minority 'Yes' points remain clearly visible on top
    for status, label in [("No", "No (Stayed)"), ("Yes", "Yes (Left)")]:
        subset = df[df["Attrition"] == status]
        ax.scatter(
            subset[x_feature],
            subset[y_feature],
            c=SCATTER_PALETTE[status],
            alpha=0.6,
            s=36,
            edgecolors="#FFFFFF",
            linewidths=0.4,
            label=label,
        )

    ax.set_title(
        f"{x_feature} vs. {y_feature} by Attrition Status",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(axis_labels.get(x_feature, x_feature), fontsize=10.5)
    ax.set_ylabel(axis_labels.get(y_feature, y_feature), fontsize=10.5)
    ax.legend(title="Attrition", frameon=True, loc="best")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> plt.Figure:
    """Plot a clean annotated Pearson correlation heatmap for key numerical features."""
    apply_light_plot_style()
    fig, ax = plt.subplots(figsize=(9.4, 6.8), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        linecolor="#FFFFFF",
        annot_kws={"size": 8.5},
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap of Key Numerical Features",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_scaling_comparison(
    raw_df: pd.DataFrame, scaled_df: pd.DataFrame
) -> plt.Figure:
    """Plot side-by-side boxplots comparing selected features before and after StandardScaler."""
    apply_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor="#FFFFFF")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")

    palette = ["#2563EB", "#0EA5E9", "#6366F1"]

    # Left: Original raw scales
    raw_melted = raw_df.melt(var_name="Feature", value_name="Value")
    sns.boxplot(
        data=raw_melted,
        x="Feature",
        y="Value",
        hue="Feature",
        palette=palette,
        dodge=False,
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Before Scaling (Original Units)", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Raw Value", fontsize=10)
    sns.despine(ax=axes[0])

    # Right: Standardized z-scores (mean = 0, std = 1)
    scaled_melted = scaled_df.melt(var_name="Feature", value_name="Z-Score")
    sns.boxplot(
        data=scaled_melted,
        x="Feature",
        y="Z-Score",
        hue="Feature",
        palette=palette,
        dodge=False,
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    axes[1].axhline(0, color="#64748B", linestyle="--", linewidth=1.1)
    axes[1].set_title(
        "After StandardScaler (Mean = 0, Std = 1)", fontsize=11.5, fontweight="bold", pad=10
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Standardized Value (Z-Score)", fontsize=10)
    sns.despine(ax=axes[1])

    fig.tight_layout(w_pad=2.5)
    return fig


@st.cache_data
def compute_feature_importance_analysis(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Compute leakage-free RF feature importances and target correlations on X_train only."""
    df_clean = df.drop(columns=NON_INFORMATIVE_COLUMNS)
    X = df_clean.drop(columns=["Attrition"])
    y = (df_clean["Attrition"] == "Yes").astype(int)

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        verbose_feature_names_out=False,
    )

    X_train_encoded = preprocessor.fit_transform(X_train)
    feature_names = preprocessor.get_feature_names_out()

    rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_encoded, y_train)

    rf_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": rf_model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_df.insert(0, "Rank", np.arange(1, len(rf_df) + 1))
    rf_df["Importance (%)"] = (rf_df["Importance"] * 100).round(2)
    rf_df["Cumulative (%)"] = (rf_df["Importance"].cumsum() * 100).round(2)

    # Point-Biserial / Pearson correlation of numerical features with binary Attrition on X_train
    corr_series = (
        X_train[num_cols]
        .apply(lambda col: col.corr(y_train))
        .dropna()
        .sort_values(ascending=True)
    )
    corr_df = pd.DataFrame(
        {
            "Feature": corr_series.index,
            "Correlation": corr_series.values,
        }
    )

    return rf_df, corr_df, len(X_train), len(X_test)


def plot_rf_feature_importance(top_rf_df: pd.DataFrame) -> plt.Figure:
    """Plot a horizontal bar chart of the Top 15 Random Forest feature importances."""
    apply_light_plot_style()
    fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    plot_df = top_rf_df.sort_values("Importance", ascending=True)
    bars = ax.barh(
        plot_df["Feature"],
        plot_df["Importance"],
        color="#2563EB",
        edgecolor="#FFFFFF",
        height=0.72,
    )

    max_val = float(plot_df["Importance"].max())
    ax.set_xlim(0, max_val * 1.18)

    for bar, val in zip(bars, plot_df["Importance"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_title(
        "Top 15 Most Important Features (Random Forest — Training Set)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Gini Feature Importance Score", fontsize=10.5)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_target_correlations(corr_df: pd.DataFrame) -> plt.Figure:
    """Plot diverging horizontal bar chart of numerical correlations with Attrition."""
    apply_light_plot_style()
    fig_height = max(5.2, len(corr_df) * 0.30 + 1.2)
    fig, ax = plt.subplots(figsize=(8.6, fig_height), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    colors = ["#EF4444" if val > 0 else "#2563EB" for val in corr_df["Correlation"]]
    bars = ax.barh(
        corr_df["Feature"],
        corr_df["Correlation"],
        color=colors,
        edgecolor="#FFFFFF",
        height=0.72,
    )

    max_abs = float(corr_df["Correlation"].abs().max())
    ax.set_xlim(-max_abs * 1.26, max_abs * 1.26)
    ax.axvline(0, color="#334155", linewidth=1.1)

    for bar, val in zip(bars, corr_df["Correlation"]):
        offset = max_abs * 0.025
        if val >= 0:
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"+{val:.3f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color="#991B1B",
            )
        else:
            ax.text(
                val - offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}",
                va="center",
                ha="right",
                fontsize=8.2,
                fontweight="bold",
                color="#1E3A8A",
            )

    ax.set_title(
        "Point-Biserial / Pearson Correlation with Attrition (Numeric Features — Training Set)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Correlation with Attrition (Red = Higher Risk, Blue = Lower Risk)", fontsize=10)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8.8)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


@st.cache_resource
def train_attrition_classifier(file_path: str) -> dict:
    """Train and cache a leakage-free RandomForest Pipeline on the 80% stratified training set."""
    df = load_data(file_path)
    df_clean = df.drop(columns=NON_INFORMATIVE_COLUMNS)

    X = df_clean.drop(columns=["Attrition"])
    y = (df_clean["Attrition"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    # Tree-based Random Forest is scale-invariant (Tab 3 Scale Check), so numeric features
    # use 'passthrough' while categorical features are one-hot encoded inside the Pipeline.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Fit strictly on training data to prevent any data leakage
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_error_rate = float(1.0 - test_accuracy)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["No (Stayed)", "Yes (Left)"],
        output_dict=True,
        zero_division=0,
    )

    # Compute training-set-only defaults (median for numeric, mode for categorical)
    # for background features not exposed in the Tab 6 prediction form.
    train_defaults: dict = {}
    for col in num_cols:
        train_defaults[col] = float(X_train[col].median())
    for col in cat_cols:
        train_defaults[col] = str(X_train[col].mode().iloc[0])

    cat_options = {col: sorted(X_train[col].unique().tolist()) for col in cat_cols}

    return {
        "model": model,
        "test_accuracy": test_accuracy,
        "test_error_rate": test_error_rate,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_cols": X.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "train_defaults": train_defaults,
        "cat_options": cat_options,
    }


def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Plot a clean, high-DPI 2x2 Confusion Matrix heatmap for the test set."""
    apply_light_plot_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.6), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    labels = ["No (Stayed)", "Yes (Left)"]
    total = int(cm.sum())
    annot_labels = np.array(
        [
            [f"{cm[i, j]:,}\n({cm[i, j] / total * 100:.1f}%)" for j in range(2)]
            for i in range(2)
        ]
    )

    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        square=True,
        linewidths=1.2,
        linecolor="#FFFFFF",
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 11, "fontweight": "bold"},
        ax=ax,
    )

    ax.set_title("Confusion Matrix (Test Set)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.tick_params(axis="both", labelsize=9.5)
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig


def format_feature_value(feature: str, value: float) -> str:
    """Format numerical feature values cleanly for observation text."""
    if feature == "MonthlyIncome":
        return f"${value:,.0f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.1f}"


# -----------------------------------------------------------------------------
# Tab Renderers
# -----------------------------------------------------------------------------
def render_data_overview_tab(df: pd.DataFrame) -> None:
    """Render Tab 1: Data Overview with problem context, schema, stats, and target balance."""
    st.title("HR Employee Attrition Classifier")
    st.markdown(
        "**Dataset:** IBM HR Analytics Employee Attrition & Performance  \n"
        f"**Source:** [Kaggle — IBM HR Analytics Attrition Dataset]({KAGGLE_DATASET_URL})"
    )

    # 1. Real-World Problem Statement
    with st.container(border=True):
        st.subheader("Project Context & Business Problem")
        st.markdown(
            "Employee attrition happens when workers leave a company, and it is a big challenge "
            "for many businesses today. When experienced employees leave, companies lose valuable "
            "skills and have to spend extra time and money hiring and training new staff. "
            "This machine learning model helps predict which employees are likely to leave before "
            "it happens. Both **Human Resources (HR) teams** and **company managers** can use "
            "these results to take early action—such as improving salaries, work conditions, or "
            "career growth—to keep their best people."
        )

    # 2. Dataset Structure & Variables
    with st.container(border=True):
        st.subheader("Dataset Structure & Variable Description")
        col_unit, col_target, col_features = st.columns(3)
        with col_unit:
            st.markdown("**Observation Unit**")
            st.write(
                "Each row represents a **single employee** with their demographic profile, "
                "job characteristics, satisfaction scores, and compensation records."
            )
        with col_target:
            st.markdown("**Target Variable**")
            st.write(
                "`Attrition` (`Yes` / `No`) — indicates whether the employee has left the "
                "company (`Yes`) or remained employed (`No`)."
            )
        with col_features:
            st.markdown("**Predictor Variables (34 Features)**")
            st.write(
                "34 attributes spanning demographics, job satisfaction, compensation, and tenure. "
                "Constant and identifier columns (`EmployeeNumber`, `EmployeeCount`, "
                "`StandardHours`, `Over18`) carry no predictive signal and will be dropped "
                "during the pre-processing step."
            )

    # 3. Dataset Dimensions (Key Metrics)
    with st.container(border=True):
        st.subheader("Dataset Dimensions")
        num_rows, num_cols = df.shape
        num_numeric = int(df.select_dtypes(include=[np.number]).shape[1])
        num_categorical = int(df.select_dtypes(exclude=[np.number]).shape[1])
        total_missing = int(df.isnull().sum().sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows (Employees)", f"{num_rows:,}")
        m2.metric("Total Columns", f"{num_cols}")
        m3.metric("Numeric / Categorical", f"{num_numeric} / {num_categorical}")
        m4.metric("Missing Values", f"{total_missing}")

    # 4. Data Preview
    with st.container(border=True):
        st.subheader("Data Preview (First 10 Rows)")
        st.dataframe(df.head(10), width="stretch")

    # 5. Data Types & Summary Statistics
    with st.container(border=True):
        st.subheader("Column Data Types & Summary Statistics")
        dtypes_col, stats_col = st.columns([1, 1.4])
        with dtypes_col:
            st.markdown("**Data Types & Integrity**")
            dtypes_df = build_dtypes_table(df)
            st.dataframe(dtypes_df, width="stretch", hide_index=True, height=360)

        with stats_col:
            st.markdown("**Summary Statistics (Numerical Features)**")
            st.dataframe(df.describe().T.round(2), width="stretch", height=360)

    # 6. Target Variable Class Distribution
    with st.container(border=True):
        st.subheader("Target Variable Distribution (`Attrition`)")
        attrition_counts = df["Attrition"].value_counts()
        attrition_pct = df["Attrition"].value_counts(normalize=True) * 100

        dist_table = pd.DataFrame(
            {
                "Attrition": attrition_counts.index,
                "Count": attrition_counts.values,
                "Percentage (%)": attrition_pct.round(2).values,
            }
        )

        chart_col, info_col = st.columns([2.2, 1])
        with chart_col:
            fig = plot_attrition_distribution(attrition_counts, attrition_pct)
            st.pyplot(fig)
            plt.close(fig)

        with info_col:
            st.markdown("**Exact Counts & Percentages**")
            st.dataframe(dist_table, width="stretch", hide_index=True)

            no_pct = attrition_pct.get("No", 0.0)
            yes_pct = attrition_pct.get("Yes", 0.0)
            st.warning(
                f"**Class Imbalance Observation:** The target variable is imbalanced: about "
                f"**{no_pct:.1f}% (`No`)** of employees stayed, while only **{yes_pct:.1f}% "
                f"(`Yes`)** left the company. Because of this gap, we use a stratified train/test "
                f"split (`stratify=y`) and check the Confusion Matrix together with Accuracy and "
                f"Error Rate during modeling."
            )


def render_data_visualization_tab(df: pd.DataFrame) -> None:
    """Render Tab 2: Interactive exploratory data visualizations and observations."""
    st.header("Exploratory Data Visualization")
    st.markdown(
        "Explore how key numerical features relate to employee attrition using histograms, "
        "box plots, and a scatter plot. Use the selector below to inspect individual "
        "distributions and compare employees who stayed versus those who left."
    )

    # -------------------------------------------------------------------------
    # 1. Interactive Numerical Feature Explorer (Histogram + Box Plot)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("1. Interactive Numerical Feature Explorer (Histogram + Box Plot)")
        selected_num = st.selectbox(
            "Select a numerical feature to compare across Attrition groups:",
            options=NUMERICAL_EXPLORER_FEATURES,
            index=NUMERICAL_EXPLORER_FEATURES.index("MonthlyIncome"),
            key="viz_num_feature",
        )

        med_yes = float(df.loc[df["Attrition"] == "Yes", selected_num].median())
        med_no = float(df.loc[df["Attrition"] == "No", selected_num].median())
        med_yes_str = format_feature_value(selected_num, med_yes)
        med_no_str = format_feature_value(selected_num, med_no)

        if med_yes < med_no:
            direction_text = (
                f"employees who left (`Attrition = Yes`) have a **lower median** (`{med_yes_str}`) "
                f"than employees who stayed (`Attrition = No`, median `{med_no_str}`)"
            )
            model_implication = (
                f"This separation suggests that lower `{selected_num}` values are linked to higher "
                "turnover risk, making this feature a useful signal for the classifier."
            )
        elif med_yes > med_no:
            direction_text = (
                f"employees who left (`Attrition = Yes`) have a **higher median** (`{med_yes_str}`) "
                f"than employees who stayed (`Attrition = No`, median `{med_no_str}`)"
            )
            model_implication = (
                f"This shift indicates that higher `{selected_num}` values are associated with "
                "increased attrition risk and can help the model separate the two classes."
            )
        else:
            direction_text = (
                f"both groups share the same median (`{med_yes_str}`), although their overall "
                "spread and tail shapes still differ slightly"
            )
            model_implication = (
                f"On its own, `{selected_num}` offers limited linear separation, so it will work "
                "best when combined with stronger predictors."
            )

        chart_col, obs_col = st.columns([2.2, 1])
        with chart_col:
            fig_num = plot_numerical_feature_comparison(df, selected_num)
            st.pyplot(fig_num)
            plt.close(fig_num)

        with obs_col:
            st.info(
                f"**Observation:** The charts compare the density distribution and spread of "
                f"`{selected_num}` for employees who stayed versus those who left. Specifically, "
                f"{direction_text}. {model_implication}"
            )

    # -------------------------------------------------------------------------
    # 2. Interactive Multivariate Analysis (Scatter Plot)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("2. Interactive Multivariate Analysis (Scatter Plot)")
        sel_x_col, sel_y_col = st.columns(2)
        with sel_x_col:
            scatter_x = st.selectbox(
                "Select X-axis numerical feature:",
                options=NUMERICAL_EXPLORER_FEATURES,
                index=NUMERICAL_EXPLORER_FEATURES.index("Age"),
                key="viz_scatter_x",
            )
        with sel_y_col:
            scatter_y = st.selectbox(
                "Select Y-axis numerical feature:",
                options=NUMERICAL_EXPLORER_FEATURES,
                index=NUMERICAL_EXPLORER_FEATURES.index("MonthlyIncome"),
                key="viz_scatter_y",
            )

        leavers = df[df["Attrition"] == "Yes"]
        stayers = df[df["Attrition"] == "No"]

        chart_col, obs_col = st.columns([2.2, 1])
        with chart_col:
            fig_scatter = plot_numerical_scatter(df, scatter_x, scatter_y)
            st.pyplot(fig_scatter)
            plt.close(fig_scatter)

        with obs_col:
            if scatter_x == "Age" and scatter_y == "MonthlyIncome":
                st.info(
                    f"**Observation:** This scatter plot shows the relationship between employee "
                    f"`Age` and `MonthlyIncome`, colored by `Attrition`. Red points (`Yes`) "
                    f"cluster most heavily in the lower-left region—younger employees with lower "
                    f"monthly pay (median age **{leavers['Age'].median():.0f}** and median income "
                    f"**${leavers['MonthlyIncome'].median():,.0f}**, versus "
                    f"**{stayers['Age'].median():.0f}** and "
                    f"**${stayers['MonthlyIncome'].median():,.0f}** for employees who stayed). "
                    "Because there is still noticeable overlap between the two groups, our "
                    "classification model will need to combine age and pay with other factors "
                    "like overtime and job role."
                )
            elif scatter_x == scatter_y:
                st.info(
                    f"**Observation:** Both axes currently show `{scatter_x}`, so all points "
                    "fall along a straight diagonal line. Choose two different numerical features "
                    "above to explore how they interact across `Attrition` classes."
                )
            else:
                pair_corr = float(df[scatter_x].corr(df[scatter_y]))
                lx = format_feature_value(scatter_x, float(leavers[scatter_x].median()))
                sx = format_feature_value(scatter_x, float(stayers[scatter_x].median()))
                ly = format_feature_value(scatter_y, float(leavers[scatter_y].median()))
                sy = format_feature_value(scatter_y, float(stayers[scatter_y].median()))
                st.info(
                    f"**Observation:** This scatter plot compares `{scatter_x}` and `{scatter_y}` "
                    f"colored by `Attrition` (overall correlation **r = {pair_corr:.2f}**). "
                    f"Employees who left (`Yes`) have medians of **{lx}** for `{scatter_x}` and "
                    f"**{ly}** for `{scatter_y}`, compared to **{sx}** and **{sy}** for employees "
                    f"who stayed (`No`). While group differences appear, the remaining overlap "
                    f"confirms that our classifier needs multiple features together rather than "
                    f"a single pair."
                )


def render_preprocessing_tab(df: pd.DataFrame) -> None:
    """Render Tab 3: Data Pre-processing steps, Before/After comparisons, and leakage note."""
    st.header("Data Pre-processing")
    st.markdown(
        "Before training classification models, raw HR data must be inspected for missing "
        "values, cleaned of non-informative columns, encoded into numeric form, and checked "
        "for feature scale differences."
    )

    # -------------------------------------------------------------------------
    # 1. Missing Value Check
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("1. Missing Value Check")
        missing_counts = df.isnull().sum()
        total_missing = int(missing_counts.sum())
        cols_with_missing = int((missing_counts > 0).sum())
        complete_rows = int(df.dropna().shape[0])

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Missing Values", f"{total_missing}")
        m2.metric("Columns with Missing Values", f"{cols_with_missing} / {df.shape[1]}")
        with m3:
            st.metric("Complete Rows", f"{complete_rows:,} / {df.shape[0]:,}")
            st.caption("100% complete")

        st.success(
            "**Missing Value Conclusion:** No missing values detected, therefore no imputation "
            "is required."
        )

        with st.expander("View Missing Value Count per Column (`df.isnull().sum()`)"):
            missing_table = pd.DataFrame(
                {
                    "Column": missing_counts.index,
                    "Missing Count": missing_counts.values,
                    "Missing (%)": (missing_counts.values / len(df) * 100).round(2),
                }
            )
            st.dataframe(missing_table, width="stretch", hide_index=True, height=280)

    # -------------------------------------------------------------------------
    # 2. Technique 1 — Dropping Constant & Identifier Columns
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("2. Technique 1 — Dropping Constant & Identifier Columns")
        st.markdown(
            "Four columns carry **zero predictive information** for employee attrition and can "
            "introduce noise or unnecessary dimensionality if kept: "
            "`EmployeeNumber` (a unique row identifier), `EmployeeCount` (constant value `1`), "
            "`StandardHours` (constant value `80`), and `Over18` (constant value `'Y'`)."
        )

        df_clean = df.drop(columns=NON_INFORMATIVE_COLUMNS)

        b1, b2, b3 = st.columns(3)
        with b1:
            st.metric("Columns Before", f"{df.shape[1]}")
            st.caption("34 predictors + 1 target")
        with b2:
            st.metric(
                "Columns After",
                f"{df_clean.shape[1]}",
                delta=f"-{len(NON_INFORMATIVE_COLUMNS)} dropped",
                delta_color="normal",
            )
            st.caption("30 predictors + 1 target")
        with b3:
            st.metric("Rows Preserved", f"{df_clean.shape[0]:,}")
            st.caption("No rows removed")

        dropped_summary = pd.DataFrame(
            {
                "Dropped Column": NON_INFORMATIVE_COLUMNS,
                "Unique Values": [int(df[c].nunique()) for c in NON_INFORMATIVE_COLUMNS],
                "Example Value(s)": [
                    f"1 to {int(df['EmployeeNumber'].max())} (unique ID)",
                    str(df["EmployeeCount"].iloc[0]),
                    str(df["StandardHours"].iloc[0]),
                    str(df["Over18"].iloc[0]),
                ],
                "Reason for Removal": [
                    "Arbitrary employee ID with no generalizable pattern",
                    "Zero variance (identical for every employee)",
                    "Zero variance (identical for every employee)",
                    "Zero variance (identical for every employee)",
                ],
            }
        )
        st.markdown("**Dropped Columns Summary**")
        st.dataframe(dropped_summary, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # 3. Technique 2 — Encoding of Categorical Variables (One-Hot Encoding)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("3. Technique 2 — Encoding of Categorical Variables (One-Hot Encoding)")
        st.markdown(
            "Machine learning algorithms require numerical inputs. After dropping constant/ID "
            "columns, the dataset has **7 categorical predictor columns**: "
            "`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, "
            "`MaritalStatus`, and `OverTime`. We apply **One-Hot Encoding** to convert each "
            "category into binary (`0`/`1`) indicator columns without introducing artificial "
            "ordinal rankings (while the target `Attrition` is mapped to `No = 0`, `Yes = 1`)."
        )

        X_clean = df_clean.drop(columns=["Attrition"])
        X_encoded_full = pd.get_dummies(
            X_clean, columns=CATEGORICAL_PREDICTOR_COLUMNS, drop_first=False, dtype=int
        )

        e1, e2, e3 = st.columns(3)
        e1.metric("Predictor Features Before", f"{X_clean.shape[1]}")
        e2.metric(
            "Predictor Features After One-Hot",
            f"{X_encoded_full.shape[1]}",
            delta=f"+{X_encoded_full.shape[1] - X_clean.shape[1]} binary columns",
        )
        e3.metric("Categorical Columns Encoded", f"{len(CATEGORICAL_PREDICTOR_COLUMNS)}")

        sample_cat_cols = ["OverTime", "BusinessTravel", "MaritalStatus"]
        raw_sample = df_clean[sample_cat_cols].head(5)
        encoded_sample = pd.get_dummies(
            df_clean[sample_cat_cols], drop_first=False, dtype=int
        ).head(5)

        col_before, col_after = st.columns([1, 1.5])
        with col_before:
            st.markdown("**Before Encoding (First 5 Rows — Raw)**")
            st.dataframe(raw_sample, width="stretch")
        with col_after:
            st.markdown("**After One-Hot Encoding (First 5 Rows — Binary)**")
            st.dataframe(encoded_sample, width="stretch")

    # -------------------------------------------------------------------------
    # 4. Technique 3 — Correlation Analysis (Numeric Features Heatmap)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("4. Technique 3 — Correlation Analysis (Numeric Features Heatmap)")
        st.markdown(
            "We inspect Pearson correlations among key numerical predictors to spot strongly "
            "related or potentially redundant variables before modeling."
        )

        corr_matrix = df_clean[CORRELATION_FEATURES].corr(numeric_only=True)
        corr_jl_inc = float(corr_matrix.loc["JobLevel", "MonthlyIncome"])
        corr_yac_role = float(corr_matrix.loc["YearsAtCompany", "YearsInCurrentRole"])
        corr_yac_mgr = float(corr_matrix.loc["YearsAtCompany", "YearsWithCurrManager"])

        chart_col, obs_col = st.columns([2.2, 1])
        with chart_col:
            fig_corr = plot_correlation_heatmap(corr_matrix)
            st.pyplot(fig_corr)
            plt.close(fig_corr)

        with obs_col:
            st.info(
                f"**Observation:** The strongest positive correlation is between `JobLevel` and "
                f"`MonthlyIncome` (**r = {corr_jl_inc:.2f}**), meaning higher job levels closely "
                f"track higher salaries. Tenure features are also strongly linked: `YearsAtCompany` "
                f"correlates closely with `YearsInCurrentRole` (**r = {corr_yac_role:.2f}**) and "
                f"`YearsWithCurrManager` (**r = {corr_yac_mgr:.2f}**). While linear models can be "
                f"sensitive to these redundant pairs, our tree-based `RandomForestClassifier` in "
                f"**Tab 5** handles correlated variables naturally."
            )

    # -------------------------------------------------------------------------
    # 5. Scale Check (Normalization / Standardization Decision)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("5. Scale Check (Normalization / Standardization Decision)")
        st.markdown(
            "Numerical predictors in this dataset have very different value ranges—for example, "
            "`MonthlyIncome` ranges from **1,009 to 19,999**, whereas satisfaction scores like "
            "`JobSatisfaction` range from **1 to 4**."
        )

        num_cols = X_clean.select_dtypes(include=[np.number]).columns.tolist()
        scale_summary = (
            X_clean[num_cols]
            .agg(["min", "max", "mean", "std"])
            .T.assign(Range=lambda d: d["max"] - d["min"])
            .sort_values("max", ascending=False)
            .round(2)
        )
        scale_summary.columns = ["Min", "Max", "Mean", "Std", "Range"]

        st.markdown("**Numerical Feature Scale Summary (Sorted by Maximum Value)**")
        st.dataframe(scale_summary, width="stretch", height=280)

        st.info(
            "**Scale Check Decision:** Because feature ranges differ widely, **distance-based "
            "models** (such as k-Nearest Neighbors) require normalization or standardization "
            "so large-scale features like `MonthlyIncome` do not dominate small-scale features. "
            "However, **tree-based models** (such as **Random Forest**) split on feature "
            "thresholds and are **scale-invariant**. Since we use **`RandomForestClassifier` "
            "in Tab 5**, we decide **not to apply normalization/standardization**—numerical "
            "features pass through unchanged (`'passthrough'`)."
        )

    # -------------------------------------------------------------------------
    # 6. Data Leakage Prevention Strategy (Mandatory Callout)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("6. Data Leakage Prevention Strategy")
        st.warning(
            "**Important — Preventing Data Leakage:** The encoding example shown on this page "
            "is strictly for **data exploration and demonstration** (and exploratory analysis "
            "like the correlation heatmap does not modify the data). During model training in "
            "**Tab 5 (Classification Model)**, `OneHotEncoder(handle_unknown='ignore')` is "
            "wrapped inside a `scikit-learn` **`Pipeline` + `ColumnTransformer`** and **fit "
            "exclusively on the training set (`X_train`)**, while numeric columns use "
            "`'passthrough'` since Random Forest does not require scaling. The fitted Pipeline "
            "is then applied unchanged to `X_test` and to user inputs in Tab 6, ensuring zero "
            "data leakage."
        )


def render_feature_importance_tab(df: pd.DataFrame) -> None:
    """Render Tab 4: Leakage-free Feature Importance & Selection analysis."""
    st.header("Feature Importance & Selection")
    st.markdown(
        "Understanding which employee attributes drive attrition helps us verify that our "
        "models learn meaningful HR patterns and guides feature selection before final modeling."
    )

    rf_df, corr_df, n_train, n_test = compute_feature_importance_analysis(df)

    # Leakage-free training-set-only disclosure
    st.info(
        f"**Leakage-Free Computation:** After dropping the 4 constant/ID columns, the dataset "
        f"was split using a stratified 80/20 split (`X_train`: **{n_train:,}** rows, `X_test`: "
        f"**{n_test:,}** rows, `random_state=42`). All feature importance scores and target "
        f"correlations below are computed **strictly on the training set (`X_train`, `y_train`)** "
        f"so no information from the test set leaks into feature evaluation."
    )

    # -------------------------------------------------------------------------
    # 1. Method 1 — Random Forest Feature Importance (Primary Method)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("1. Method 1 — Random Forest Feature Importance (Primary Method)")
        st.markdown(
            "Because this dataset contains both numerical and categorical attributes, we encode "
            "categorical columns with `OneHotEncoder(handle_unknown='ignore')` and fit a "
            "`RandomForestClassifier(n_estimators=200, random_state=42)` on the training set. "
            "Unlike linear metrics, Random Forest naturally captures non-linear patterns and "
            "feature interactions across all encoded predictors."
        )

        top15_df = rf_df.head(15)
        top3_names = ", ".join(f"`{name}`" for name in top15_df["Feature"].head(3))
        top15_cum_pct = float(top15_df["Importance (%)"].sum())

        chart_col, interp_col = st.columns([2.2, 1])
        with chart_col:
            fig_rf = plot_rf_feature_importance(top15_df)
            st.pyplot(fig_rf)
            plt.close(fig_rf)

        with interp_col:
            st.info(
                f"**Interpretation:** The top three predictors of employee attrition in the "
                f"training set are {top3_names}. Together, the **Top 15 features** account for "
                f"**{top15_cum_pct:.1f}%** of the Random Forest's total predictive importance, "
                f"showing that compensation, career stage/age, tenure, and overtime workload "
                f"are the primary drivers of turnover."
            )

        st.markdown("**All Encoded Features Ranked by Random Forest Importance**")
        display_rf_df = rf_df.copy()
        display_rf_df["Importance"] = display_rf_df["Importance"].round(4)
        st.dataframe(display_rf_df, width="stretch", hide_index=True, height=280)

    # -------------------------------------------------------------------------
    # 2. Method 2 — Point-Biserial / Pearson Correlation with Target
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("2. Method 2 — Point-Biserial / Pearson Correlation with Target (Numeric)")
        st.markdown(
            "To cross-check our Random Forest rankings with a directional linear measure, we "
            "compute the Pearson (Point-Biserial) correlation between each numerical predictor "
            "and the binary target `Attrition` (`0 = No`, `1 = Yes`) on `X_train`."
        )

        strongest_neg = corr_df.iloc[0]
        strongest_pos = corr_df.iloc[-1]

        chart_col, comp_col = st.columns([2.2, 1])
        with chart_col:
            fig_corr = plot_target_correlations(corr_df)
            st.pyplot(fig_corr)
            plt.close(fig_corr)

        with comp_col:
            st.info(
                f"**Comparison with Random Forest:** The strongest negative numeric correlation "
                f"is `{strongest_neg['Feature']}` (**r = {strongest_neg['Correlation']:.3f}**), "
                f"meaning higher values reduce turnover risk, while the strongest positive "
                f"correlation is `{strongest_pos['Feature']}` "
                f"(**r = +{strongest_pos['Correlation']:.3f}**). Both methods strongly agree on "
                f"core numeric drivers like `MonthlyIncome`, `Age`, `TotalWorkingYears`, and "
                f"`JobLevel`. However, they differ where non-linearity or data type matters: "
                f"categorical features such as `OverTime` cannot appear in numerical correlation "
                f"yet rank near the top in Random Forest."
            )

    # -------------------------------------------------------------------------
    # 3. Interpretation & Link to Tab 2
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("3. Interpretation & Connection to Tab 2 Visual Findings")

        top5_list = rf_df.head(5)[["Rank", "Feature", "Importance (%)"]]
        bottom5_list = rf_df.tail(5)[["Rank", "Feature", "Importance (%)"]]

        c_top, c_bottom = st.columns(2)
        with c_top:
            st.markdown("**Top 5 Most Important Features**")
            st.dataframe(top5_list, width="stretch", hide_index=True)
        with c_bottom:
            st.markdown("**Bottom 5 Least Important Features**")
            st.dataframe(bottom5_list, width="stretch", hide_index=True)

        top_feat_str = ", ".join(f"`{f}`" for f in rf_df["Feature"].head(4))
        low_feat_str = ", ".join(f"`{f}`" for f in rf_df["Feature"].tail(3))

        st.success(
            f"**HR & Modeling Takeaway:** The highest-ranked predictors ({top_feat_str}) make "
            f"clear practical sense for HR—employees who earn less, are earlier in their "
            f"careers, or work frequent overtime face higher burnout and stronger incentives to "
            f"leave. These rankings directly confirm our **Tab 2** visualizations, where the "
            f"`MonthlyIncome` histogram/boxplot and the `Age` vs. `MonthlyIncome` scatter plot "
            f"both highlighted elevated turnover among younger, lower-paid employees. Meanwhile, "
            f"the lowest-ranked encoded categories ({low_feat_str}) contribute less than 0.2% "
            f"each, showing why our Random Forest model in **Tab 5** focuses primarily on the "
            f"strongest retention signals."
        )


def render_sidebar_summary(artifacts: dict) -> None:
    """Render the persistent Test Set Model Performance summary in the sidebar."""
    with st.sidebar:
        st.subheader("Model Performance (Test Set)")
        st.caption("Random Forest Classifier (`n_estimators=200`, `class_weight='balanced'`)")

        st.metric("Test Accuracy", f"{artifacts['test_accuracy'] * 100:.2f}%")
        st.metric(
            "Test Error Rate (1 - Accuracy)",
            f"{artifacts['test_error_rate'] * 100:.2f}%",
        )

        st.divider()
        st.caption(
            f"Evaluated on **{artifacts['n_test']:,}** held-out test employees "
            f"(80/20 stratified split; **{artifacts['n_train']:,}** training samples)."
        )


def render_classification_model_tab(artifacts: dict) -> None:
    """Render Tab 5: Leakage-free Random Forest classification model & evaluation."""
    st.header("Classification Model")
    st.markdown(
        "Train and evaluate our employee attrition classifier using a leakage-free "
        "`scikit-learn` pipeline and held-out test set metrics."
    )

    # -------------------------------------------------------------------------
    # 1. Model Choice & Leakage-Free Pipeline Explanation
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("1. Model Choice & Leakage-Free Pipeline Design")
        st.markdown(
            "We selected a **`RandomForestClassifier`** (`n_estimators=200`, `random_state=42`, "
            "`class_weight='balanced'`) because it handles mixed numerical and one-hot encoded "
            "categorical features effectively while capturing non-linear relationships across "
            "compensation, tenure, and workload. Consistent with our **Tab 3 Scale Check decision**, "
            "tree-based ensembles split on feature thresholds and are scale-invariant, so numerical "
            "columns pass through directly (`'passthrough'`) while categorical columns are encoded "
            "with `OneHotEncoder(handle_unknown='ignore')`."
        )
        st.info(
            "**Leakage-Free Workflow:** After removing the 4 constant/ID columns, the data is "
            "partitioned via an **80/20 stratified train/test split** (`random_state=42`) to "
            "preserve the ~84% / 16% class ratio in both sets. Wrapping `ColumnTransformer` and "
            "`RandomForestClassifier` inside a single `scikit-learn Pipeline` ensures all encoding "
            "rules and tree splits are **fit exclusively on `X_train` and `y_train`**, preventing "
            "any test-set data leakage."
        )

    # -------------------------------------------------------------------------
    # 2. Test Set Performance Metrics
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("2. Test Set Performance Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{artifacts['test_accuracy'] * 100:.2f}%")
        m2.metric(
            "Test Error Rate (1 - Accuracy)",
            f"{artifacts['test_error_rate'] * 100:.2f}%",
        )
        m3.metric("Training Samples", f"{artifacts['n_train']:,}")
        m4.metric("Test Samples", f"{artifacts['n_test']:,}")

    # -------------------------------------------------------------------------
    # 3. Confusion Matrix (2x2)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("3. Confusion Matrix (Test Set)")

        cm = artifacts["confusion_matrix"]
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        total_correct = tn + tp
        total_wrong = fp + fn

        cm_col, obs_col = st.columns([1.4, 1.6])
        with cm_col:
            fig_cm = plot_confusion_matrix(cm)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with obs_col:
            st.info(
                f"**How to Read This Confusion Matrix:** Out of **{artifacts['n_test']:,}** "
                f"test employees, the model classified **{total_correct:,}** correctly "
                f"(**{tn:,}** stayed and **{tp:,}** left) and made **{total_wrong:,}** "
                f"mistakes (**{fp:,}** false alarms and **{fn:,}** missed leavers). "
                f"This directly produces our Test Accuracy of "
                f"**{artifacts['test_accuracy'] * 100:.2f}%** and Test Error Rate of "
                f"**{artifacts['test_error_rate'] * 100:.2f}%**. Because most employees in the "
                f"dataset stayed (~84%), the model is much stronger at identifying employees "
                f"who stay than catching every employee who leaves."
            )


def render_prediction_tab(artifacts: dict) -> None:
    """Render Tab 6: Interactive employee attrition risk prediction using the Tab 5 Pipeline."""
    st.header("Make a Prediction")
    st.markdown(
        "Enter an employee's profile below to predict their attrition risk using the "
        "leakage-free `RandomForestClassifier` pipeline trained in **Tab 5**. Any remaining "
        "background attributes not shown in the form are automatically filled with their "
        "training-set median (numerical) or mode (categorical) values."
    )

    defaults = artifacts["train_defaults"]
    cat_options = artifacts["cat_options"]

    satisfaction_labels = {
        1: "1 - Low",
        2: "2 - Medium",
        3: "3 - High",
        4: "4 - Very High",
    }
    wlb_labels = {
        1: "1 - Bad",
        2: "2 - Good",
        3: "3 - Better",
        4: "4 - Best",
    }

    with st.container(border=True):
        st.subheader("Employee Profile Input Form")
        with st.form("attrition_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Profile & Role**")
                age = st.slider(
                    "Age (Years)",
                    min_value=18,
                    max_value=60,
                    value=int(round(defaults["Age"])),
                )
                marital_status = st.selectbox(
                    "Marital Status",
                    options=cat_options["MaritalStatus"],
                    index=cat_options["MaritalStatus"].index(defaults["MaritalStatus"]),
                )
                department = st.selectbox(
                    "Department",
                    options=cat_options["Department"],
                    index=cat_options["Department"].index(defaults["Department"]),
                )
                job_role = st.selectbox(
                    "Job Role",
                    options=cat_options["JobRole"],
                    index=cat_options["JobRole"].index(defaults["JobRole"]),
                )
                job_level = st.selectbox(
                    "Job Level (1 = Entry, 5 = Executive)",
                    options=[1, 2, 3, 4, 5],
                    index=[1, 2, 3, 4, 5].index(int(round(defaults["JobLevel"]))),
                )

            with col2:
                st.markdown("**Compensation & Tenure**")
                monthly_income = st.number_input(
                    "Monthly Income ($)",
                    min_value=1000,
                    max_value=25000,
                    value=int(round(defaults["MonthlyIncome"])),
                    step=250,
                )
                stock_option_level = st.selectbox(
                    "Stock Option Level (0–3)",
                    options=[0, 1, 2, 3],
                    index=[0, 1, 2, 3].index(int(round(defaults["StockOptionLevel"]))),
                )
                total_working_years = st.slider(
                    "Total Working Years",
                    min_value=0,
                    max_value=40,
                    value=int(round(defaults["TotalWorkingYears"])),
                )
                years_at_company = st.slider(
                    "Years at Company",
                    min_value=0,
                    max_value=40,
                    value=int(round(defaults["YearsAtCompany"])),
                )
                distance_from_home = st.slider(
                    "Distance From Home (Miles)",
                    min_value=1,
                    max_value=30,
                    value=int(round(defaults["DistanceFromHome"])),
                )

            with col3:
                st.markdown("**Work Conditions & Satisfaction**")
                overtime = st.selectbox(
                    "OverTime",
                    options=cat_options["OverTime"],
                    index=cat_options["OverTime"].index(defaults["OverTime"]),
                )
                business_travel = st.selectbox(
                    "Business Travel",
                    options=cat_options["BusinessTravel"],
                    index=cat_options["BusinessTravel"].index(defaults["BusinessTravel"]),
                )
                job_satisfaction = st.selectbox(
                    "Job Satisfaction",
                    options=[1, 2, 3, 4],
                    index=[1, 2, 3, 4].index(int(round(defaults["JobSatisfaction"]))),
                    format_func=lambda v: satisfaction_labels[v],
                )
                work_life_balance = st.selectbox(
                    "Work-Life Balance",
                    options=[1, 2, 3, 4],
                    index=[1, 2, 3, 4].index(int(round(defaults["WorkLifeBalance"]))),
                    format_func=lambda v: wlb_labels[v],
                )
                environment_satisfaction = st.selectbox(
                    "Environment Satisfaction",
                    options=[1, 2, 3, 4],
                    index=[1, 2, 3, 4].index(
                        int(round(defaults["EnvironmentSatisfaction"]))
                    ),
                    format_func=lambda v: satisfaction_labels[v],
                )

            st.write("")
            submitted = st.form_submit_button(
                "Predict Attrition Risk",
                type="primary",
                width="stretch",
            )

    if submitted:
        # Build complete 30-feature input row using training-set defaults + user inputs
        input_row = defaults.copy()
        input_row.update(
            {
                "Age": age,
                "MonthlyIncome": monthly_income,
                "OverTime": overtime,
                "JobRole": job_role,
                "Department": department,
                "BusinessTravel": business_travel,
                "TotalWorkingYears": total_working_years,
                "YearsAtCompany": years_at_company,
                "DistanceFromHome": distance_from_home,
                "JobLevel": job_level,
                "MaritalStatus": marital_status,
                "JobSatisfaction": job_satisfaction,
                "WorkLifeBalance": work_life_balance,
                "EnvironmentSatisfaction": environment_satisfaction,
                "StockOptionLevel": stock_option_level,
            }
        )

        input_df = pd.DataFrame([input_row])[artifacts["feature_cols"]]
        model = artifacts["model"]
        pred_class = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        prob_no = float(proba[0])
        prob_yes = float(proba[1])

        with st.container(border=True):
            st.subheader("Prediction Result")
            res_col, prob_col = st.columns(2)

            with res_col:
                st.markdown("**Predicted Class**")
                if pred_class == 1:
                    st.error("**Yes (High Attrition Risk)**")
                    st.write(
                        "This employee profile shows elevated risk of leaving the company. "
                        "HR may consider a proactive check-in on workload, pay, or growth."
                    )
                else:
                    st.success("**No (Low Attrition Risk)**")
                    st.write(
                        "This employee profile is predicted to remain with the company "
                        "under current conditions."
                    )

            with prob_col:
                st.markdown("**Class Probabilities**")
                p1, p2 = st.columns(2)
                p1.metric("Attrition = Yes", f"{prob_yes * 100:.1f}%")
                p2.metric("Attrition = No", f"{prob_no * 100:.1f}%")

                st.caption(f"Probability of Attrition = Yes ({prob_yes * 100:.1f}%)")
                st.progress(prob_yes)
                st.caption(f"Probability of Attrition = No ({prob_no * 100:.1f}%)")
                st.progress(prob_no)

            st.caption(
                f"Reliability Note: This prediction is generated by the held-out-validated "
                f"Random Forest pipeline (Test Accuracy: **{artifacts['test_accuracy'] * 100:.2f}%**, "
                f"Test Error Rate: **{artifacts['test_error_rate'] * 100:.2f}%**, also shown in the "
                f"sidebar) and should be used as a decision-support signal rather than a guarantee."
            )


# -----------------------------------------------------------------------------
# Main Application Entry Point
# -----------------------------------------------------------------------------
def main() -> None:
    """Configure the Streamlit page, load the dataset, and render application tabs."""
    st.set_page_config(page_title="HR Employee Attrition Classifier", layout="wide")
    inject_custom_css()

    data_path = resolve_data_path()
    if not data_path.exists():
        st.error(
            f"Dataset file not found at `{PRIMARY_DATA_PATH}` or `{FALLBACK_DATA_PATH}`. "
            "Please place `hr_attrition.csv` in the `data/` directory and reload the app."
        )
        st.stop()

    df = load_data(str(data_path))
    model_artifacts = train_attrition_classifier(str(data_path))
    render_sidebar_summary(model_artifacts)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Data Overview",
            "2. Data Visualization",
            "3. Data Pre-processing",
            "4. Feature Importance & Selection",
            "5. Classification Model",
            "6. Make a Prediction",
        ]
    )

    with tab1:
        render_data_overview_tab(df)

    with tab2:
        render_data_visualization_tab(df)

    with tab3:
        render_preprocessing_tab(df)

    with tab4:
        render_feature_importance_tab(df)

    with tab5:
        render_classification_model_tab(model_artifacts)

    with tab6:
        render_prediction_tab(model_artifacts)


if __name__ == "__main__":
    main()
