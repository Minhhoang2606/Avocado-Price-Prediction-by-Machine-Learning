"""
Dataset quality audit and Exploratory Data Analysis (EDA) script
for the Avocado Price Forecasting project.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# Output paths for raw data and generated figures inside the repository
RAW_DATA_PATH = Path("avocado.csv")
WORKSPACE_FIG_DIR = Path("data/08_reporting/article")

TOTAL_US_REGIONS = ["TotalUS"]
MACRO_REGIONS = [
    "California",
    "GreatLakes",
    "Midsouth",
    "Northeast",
    "Plains",
    "SouthCentral",
    "Southeast",
    "West",
]


def save_figure(fig: plt.Figure, filename: str) -> None:
    """
    Save a matplotlib figure to the repository reporting directory at high resolution
    and close the figure handle to free memory.

    Args:
        fig: Completed matplotlib Figure instance.
        filename: Output image filename (e.g., 'fig1_price_trend_by_type.png').
    """
    WORKSPACE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WORKSPACE_FIG_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def audit_dataset(raw_path: Path) -> pd.DataFrame:
    """
    Load the raw CSV, audit schema/missingness/zeros, verify the 3-tier region hierarchy
    (TotalUS, macro-regions, city markets), check weekly date continuity, and print the
    chronological 80/20 split boundary.

    Args:
        raw_path: Path to raw avocado.csv.

    Returns:
        Cleaned DataFrame containing only the 45 non-overlapping city/metro markets,
        sorted chronologically within each (region, type) series.
    """
    df_raw = pd.read_csv(raw_path)
    df_raw["Date"] = pd.to_datetime(df_raw["Date"])

    print("=== 1. RAW DATASET AUDIT ===")
    print(f"Raw shape: {df_raw.shape}")
    print(f"Columns: {list(df_raw.columns)}")
    print(f"Null counts: {df_raw.isnull().sum().to_dict()}")
    print(
        f"Date range: {df_raw['Date'].min().date()} to {df_raw['Date'].max().date()} "
        f"({df_raw['Date'].nunique()} unique weekly dates)"
    )

    sorted_dates = sorted(df_raw["Date"].unique())
    step_counts = pd.Series(sorted_dates).diff().value_counts().to_dict()
    print(f"Date step distribution: {step_counts}")

    zero_counts = (df_raw.select_dtypes("number") == 0).sum().to_dict()
    print(f"Zero counts in numeric columns: {zero_counts}")

    # Inspect the 3-tier geographic hierarchy to prevent volume distortion and double-counting
    total_us_df = df_raw[df_raw["region"].isin(TOTAL_US_REGIONS)]
    macro_df = df_raw[df_raw["region"].isin(MACRO_REGIONS)]
    city_df = df_raw[~df_raw["region"].isin(TOTAL_US_REGIONS + MACRO_REGIONS)]

    total_us_vol = total_us_df["Total Volume"].sum()
    macro_vol = macro_df["Total Volume"].sum()
    city_vol = city_df["Total Volume"].sum()

    print("\n=== 2. REGION HIERARCHY AUDIT ===")
    print(
        f"TotalUS       | regions={total_us_df['region'].nunique():2d} | rows={len(total_us_df):5d} "
        f"| Total Volume={total_us_vol:,.0f} (100.00%)"
    )
    print(
        f"Macro-regions | regions={macro_df['region'].nunique():2d} | rows={len(macro_df):5d} "
        f"| Total Volume={macro_vol:,.0f} ({macro_vol / total_us_vol * 100:.2f}%)"
    )
    print(
        f"City markets  | regions={city_df['region'].nunique():2d} | rows={len(city_df):5d} "
        f"| Total Volume={city_vol:,.0f} ({city_vol / total_us_vol * 100:.2f}%)"
    )

    # Drop the exported index artifact and overlapping aggregate regions
    df_clean = (
        city_df.drop(columns=["Unnamed: 0"], errors="ignore")
        .sort_values(["region", "type", "Date"])
        .reset_index(drop=True)
    )

    series_counts = df_clean.groupby(["region", "type"]).size()
    incomplete = series_counts[series_counts < len(sorted_dates)]
    print(f"\nCleaned dataset shape (45 city markets): {df_clean.shape}")
    print(f"Total (region, type) series: {len(series_counts)}")
    for (reg, avo_type), cnt in incomplete.items():
        present_dates = set(
            df_clean[(df_clean["region"] == reg) & (df_clean["type"] == avo_type)]["Date"]
        )
        missing_dates = [str(pd.Timestamp(d).date()) for d in sorted_dates if d not in present_dates]
        print(f"Incomplete series ({reg}, {avo_type}): {cnt}/{len(sorted_dates)} weeks | missing={missing_dates}")

    # Verify the ~80/20 chronological split boundary
    cutoff_date = pd.Timestamp(sorted_dates[135])
    train_mask = df_clean["Date"] < cutoff_date
    test_mask = df_clean["Date"] >= cutoff_date
    print(
        f"\nChronological 80/20 split cutoff: {cutoff_date.date()} | "
        f"train_weeks=135, test_weeks={len(sorted_dates) - 135} | "
        f"train_rows={train_mask.sum()}, test_rows={test_mask.sum()} "
        f"({test_mask.mean() * 100:.2f}% test)"
    )

    return df_clean


def print_eda_statistics(df_clean: pd.DataFrame) -> None:
    """
    Compute and print descriptive statistics, type-level quantiles, weekly peaks/troughs,
    city price spreads, and Pearson correlations across the 45 city markets.
    """
    print("\n=== 3. CLEANED EDA STATISTICS (45 CITY MARKETS) ===")
    p = df_clean["AveragePrice"]
    print(
        f"Overall AveragePrice -> mean=${p.mean():.4f}, median=${p.median():.4f}, "
        f"std=${p.std():.4f}, min=${p.min():.2f}, max=${p.max():.2f}"
    )

    medians = {}
    for avo_type, grp in df_clean.groupby("type"):
        s = grp["AveragePrice"]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        medians[avo_type] = s.median()
        print(
            f"Type={avo_type:12s} | n={len(s):4d} | mean=${s.mean():.4f} | median=${s.median():.4f} | "
            f"std=${s.std():.4f} | Q1=${q1:.2f} | Q3=${q3:.2f} | IQR=${q3 - q1:.2f} | "
            f"min=${s.min():.2f} | max=${s.max():.2f}"
        )
    premium_abs = medians["organic"] - medians["conventional"]
    premium_pct = premium_abs / medians["conventional"] * 100
    print(f"Organic median premium over conventional: +${premium_abs:.2f} (+{premium_pct:.1f}%)")

    # Compute weekly mean price peaks and troughs by avocado type
    weekly = (
        df_clean.groupby(["Date", "type"])["AveragePrice"]
        .mean()
        .reset_index()
    )
    for avo_type in ["conventional", "organic"]:
        sub = weekly[weekly["type"] == avo_type]
        peak = sub.loc[sub["AveragePrice"].idxmax()]
        trough = sub.loc[sub["AveragePrice"].idxmin()]
        print(
            f"Weekly mean ({avo_type:12s}) | Peak: ${peak['AveragePrice']:.4f} on {peak['Date'].date()} "
            f"| Min: ${trough['AveragePrice']:.4f} on {trough['Date'].date()}"
        )

    # Identify top and bottom city markets by mean AveragePrice
    reg_means = df_clean.groupby("region")["AveragePrice"].mean().sort_values(ascending=False)
    print("\nTop 5 most expensive city markets:")
    for reg, val in reg_means.head(5).items():
        print(f"  {reg:22s}: ${val:.4f}")
    print("Bottom 5 least expensive city markets:")
    for reg, val in reg_means.tail(5).items():
        print(f"  {reg:22s}: ${val:.4f}")
    print(
        f"Regional mean spread (#1 vs #45): ${reg_means.iloc[0] - reg_means.iloc[-1]:.4f} "
        f"({reg_means.index[0]} ${reg_means.iloc[0]:.4f} vs {reg_means.index[-1]} ${reg_means.iloc[-1]:.4f})"
    )

    # Evaluate supply-price correlation before/after log1p and inspect multicollinearity
    df_corr_tmp = df_clean.copy()
    df_corr_tmp["log1p_Total_Volume"] = np.log1p(df_corr_tmp["Total Volume"])
    print("\nSupply-Price Pearson correlations:")
    print(
        f"  Overall   | raw Total Volume: {df_corr_tmp['AveragePrice'].corr(df_corr_tmp['Total Volume']):.4f} "
        f"| log1p(Total Volume): {df_corr_tmp['AveragePrice'].corr(df_corr_tmp['log1p_Total_Volume']):.4f}"
    )
    for avo_type, grp in df_corr_tmp.groupby("type"):
        print(
            f"  {avo_type:10s}| raw Total Volume: {grp['AveragePrice'].corr(grp['Total Volume']):.4f} "
            f"| log1p(Total Volume): {grp['AveragePrice'].corr(grp['log1p_Total_Volume']):.4f}"
        )

    num_cols = [
        "AveragePrice",
        "Total Volume",
        "4046",
        "4225",
        "4770",
        "Total Bags",
        "Small Bags",
        "Large Bags",
        "XLarge Bags",
        "year",
    ]
    corr_mat = df_clean[num_cols].corr()
    print("\nKey multicollinearity pairs:")
    for c1, c2 in [
        ("Total Volume", "4046"),
        ("Total Volume", "4225"),
        ("Total Volume", "Total Bags"),
        ("Total Bags", "Small Bags"),
        ("4046", "Small Bags"),
    ]:
        print(f"  {c1:14s} vs {c2:12s}: {corr_mat.loc[c1, c2]:.4f}")


def generate_eda_figures(df_clean: pd.DataFrame) -> None:
    """
    Generate 5 publication-grade EDA figures on the cleaned 45-city-market dataset
    and save them to the repository reporting directory.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {"conventional": "#1f77b4", "organic": "#e67e22"}

    # --- Figure 1: Weekly average price trajectory and cross-market IQR ---
    weekly_stats = (
        df_clean.groupby(["Date", "type"])["AveragePrice"]
        .agg(
            mean="mean",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for avo_type, label in [("organic", "Organic"), ("conventional", "Conventional")]:
        sub = weekly_stats[weekly_stats["type"] == avo_type]
        color = palette[avo_type]
        ax.plot(sub["Date"], sub["mean"], label=f"{label} (Weekly Mean)", color=color, linewidth=2.1)
        ax.fill_between(sub["Date"], sub["q25"], sub["q75"], color=color, alpha=0.14, label=f"{label} (IQR across markets)")

    # Annotate 2017 peak prices in open whitespace for both avocado types
    org_sub = weekly_stats[weekly_stats["type"] == "organic"]
    org_peak = org_sub.loc[org_sub["mean"].idxmax()]
    ax.annotate(
        f"Organic peak: ${org_peak['mean']:.2f}\n({org_peak['Date'].strftime('%b %Y')})",
        xy=(org_peak["Date"], org_peak["mean"]),
        xytext=(org_peak["Date"] - pd.Timedelta(days=190), org_peak["mean"] + 0.16),
        arrowprops=dict(arrowstyle="->", color="#b35900", lw=1.3),
        fontsize=9.5,
        fontweight="bold",
        color="#7a3b00",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#e67e22", alpha=0.95),
    )

    conv_sub = weekly_stats[weekly_stats["type"] == "conventional"]
    conv_peak = conv_sub.loc[conv_sub["mean"].idxmax()]
    ax.annotate(
        f"Conventional peak: ${conv_peak['mean']:.2f}\n({conv_peak['Date'].strftime('%b %Y')})",
        xy=(conv_peak["Date"], conv_peak["mean"]),
        xytext=(conv_peak["Date"] - pd.Timedelta(days=255), 0.90),
        arrowprops=dict(arrowstyle="->", color="#124e78", lw=1.3, connectionstyle="arc3,rad=0.15"),
        fontsize=9.5,
        fontweight="bold",
        color="#0e3b5c",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#1f77b4", alpha=0.95),
    )

    ax.set_title("Weekly Average Avocado Price Over Time (45 City Markets, 2015–2018)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Average Price (USD)", fontsize=11)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(0.70, 2.48)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=9)
    fig.tight_layout()
    save_figure(fig, "fig1_price_trend_by_type.png")

    # --- Figure 2: Price distribution by avocado type (Violin + Boxplot) ---
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.violinplot(
        data=df_clean,
        x="type",
        y="AveragePrice",
        hue="type",
        palette=palette,
        inner="box",
        cut=0,
        legend=False,
        ax=ax,
    )
    for idx, avo_type in enumerate(["conventional", "organic"]):
        med = df_clean[df_clean["type"] == avo_type]["AveragePrice"].median()
        ax.text(
            idx + 0.08,
            med,
            f"Median: ${med:.2f}",
            va="center",
            fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#444444", alpha=0.9),
        )
    ax.set_title("Price Distribution by Avocado Type (45 City Markets)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Avocado Type", fontsize=11)
    ax.set_ylabel("Average Price (USD)", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Conventional", "Organic"], fontsize=11)
    fig.tight_layout()
    save_figure(fig, "fig2_price_by_type.png")

    # --- Figure 3: Mean price dispersion across the 45 city markets ---
    reg_means = df_clean.groupby("region")["AveragePrice"].mean().sort_values(ascending=True)
    overall_mean = df_clean["AveragePrice"].mean()
    colors = []
    n_reg = len(reg_means)
    for i in range(n_reg):
        if i < 5:
            colors.append("#2a9d8f")  # Bottom 5 least expensive markets
        elif i >= n_reg - 5:
            colors.append("#d95f02")  # Top 5 most expensive markets
        else:
            colors.append("#64748b")  # Middle tier markets

    fig, ax = plt.subplots(figsize=(10, 12.5))
    ax.axvline(overall_mean, color="#1e293b", linestyle="--", linewidth=1.3, zorder=1, label=f"45-Market Mean (${overall_mean:.2f})")
    bars = ax.barh(reg_means.index, reg_means.values, color=colors, edgecolor="none", height=0.72, zorder=2)
    for bar, val in zip(bars, reg_means.values):
        ax.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${val:.2f}",
            va="center",
            fontsize=8.5,
            color="#1e293b",
            zorder=3,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
        )
    ax.set_xlim(0, reg_means.max() + 0.22)
    ax.set_title("Mean Avocado Price Across 45 Non-Overlapping City Markets", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Average Price (USD)", fontsize=11)
    ax.set_ylabel("City / Metro Market", fontsize=11)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    fig.tight_layout()
    save_figure(fig, "fig3_regional_price_dispersion.png")

    # --- Figure 4a: Raw Total Volume vs log1p(Total Volume) against AveragePrice ---
    df_plot = df_clean.copy()
    df_plot["log1p_volume"] = np.log1p(df_plot["Total Volume"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharey=True)
    for avo_type, label in [("conventional", "Conventional"), ("organic", "Organic")]:
        sub = df_plot[df_plot["type"] == avo_type]
        axes[0].scatter(
            sub["Total Volume"],
            sub["AveragePrice"],
            color=palette[avo_type],
            alpha=0.24,
            s=14,
            label=label,
        )
        axes[1].scatter(
            sub["log1p_volume"],
            sub["AveragePrice"],
            color=palette[avo_type],
            alpha=0.24,
            s=14,
            label=label,
        )

    axes[0].set_title("Raw Total Volume vs. Average Price", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Total Volume (Units Sold)", fontsize=10.5)
    axes[0].set_ylabel("Average Price (USD)", fontsize=10.5)
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].set_title("log1p(Total Volume) vs. Average Price", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("log1p(Total Volume)", fontsize=10.5)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("Supply–Price Relationship Before and After Log Transformation (45 City Markets)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig4a_volume_vs_price_log.png")

    # --- Figure 4b: Lower-triangle annotated correlation heatmap ---
    num_cols = [
        "AveragePrice",
        "Total Volume",
        "4046",
        "4225",
        "4770",
        "Total Bags",
        "Small Bags",
        "Large Bags",
        "XLarge Bags",
        "year",
    ]
    corr = df_clean[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10, 7.8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.82},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (45 Non-Overlapping City Markets)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    save_figure(fig, "fig4b_correlation_heatmap.png")


def generate_workflow_diagram() -> None:
    """
    Render a clean 8-stage horizontal workflow diagram (fig0_pipeline_workflow.png)
    so the architecture renders reliably across Hashnode, Medium, and GitHub.
    """
    fig, ax = plt.subplots(figsize=(13.5, 4.8), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # Define 8 stages arranged in two left-to-right rows with cohesive color groups
    stages = [
        # Row 1: Data Audit & Feature Engineering (slate-blue)
        (3.0, 23.0, "1. Raw CSV", "avocado.csv (18,249 rows)", "#eff6ff", "#1f77b4", "#0e3b5c"),
        (27.5, 23.0, "2. Dataset Audit", "45 Non-Overlapping Cities", "#eff6ff", "#1f77b4", "#0e3b5c"),
        (52.0, 23.0, "3. Hypothesis EDA", "Trends, Skew & Collinearity", "#eff6ff", "#1f77b4", "#0e3b5c"),
        (76.5, 23.0, "4. Gap-Safe Features", "W-SUN Lags, Rolling & Sin/Cos", "#f0fdfa", "#2a9d8f", "#134e4a"),
        # Row 2: Validation, Tuning, Diagnostics & Deployment (teal -> warm amber)
        (3.0, 5.0, "5. Chronological Split", "Cutoff 2017-08-06 & Date CV", "#f0fdfa", "#2a9d8f", "#134e4a"),
        (27.5, 5.0, "6. Model Benchmarks", "Naive Floor, Linear & Trees", "#f0fdfa", "#2a9d8f", "#134e4a"),
        (52.0, 5.0, "7. Time-Aware Tuning", "best_estimator_ & Diagnostics", "#fff7ed", "#e67e22", "#7a3b00"),
        (76.5, 5.0, "8. Explain & Deploy", "Permutation Imp. & Kedro", "#fff7ed", "#e67e22", "#7a3b00"),
    ]

    box_w, box_h = 20.5, 9.2
    for x, y, title, subtitle, fc, ec, tc in stages:
        card = FancyBboxPatch(
            (x, y),
            box_w,
            box_h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
            zorder=2,
        )
        ax.add_patch(card)
        ax.text(x + box_w / 2, y + 6.0, title, ha="center", va="center", fontsize=11, fontweight="bold", color=tc, zorder=3)
        ax.text(x + box_w / 2, y + 2.8, subtitle, ha="center", va="center", fontsize=9.1, color="#334155", zorder=3)

    # Draw horizontal arrows across Row 1 and Row 2
    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#475569", lw=1.7, zorder=4)
    for row_y in (23.0 + box_h / 2, 5.0 + box_h / 2):
        for x_start in (3.0, 27.5, 52.0):
            ax.annotate(
                "",
                xy=(x_start + 24.5 - 0.45, row_y),
                xytext=(x_start + box_w + 0.45, row_y),
                arrowprops=arrow_kw,
            )

    # Draw a clean stepped connector from Stage 4 (Row 1 right) down-left to Stage 5 (Row 2 left)
    mid_y = 18.6
    x4_mid = 76.5 + box_w / 2
    x5_mid = 3.0 + box_w / 2
    ax.plot([x4_mid, x4_mid, x5_mid], [23.0 - 0.35, mid_y, mid_y], color="#475569", linewidth=1.7, zorder=1)
    ax.annotate(
        "",
        xy=(x5_mid, 5.0 + box_h + 0.45),
        xytext=(x5_mid, mid_y),
        arrowprops=arrow_kw,
    )

    ax.text(
        50,
        36.8,
        "End-to-End Leak-Free Avocado Price Forecasting Workflow",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    WORKSPACE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WORKSPACE_FIG_DIR / "fig0_pipeline_workflow.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cleaned_df = audit_dataset(RAW_DATA_PATH)
    print_eda_statistics(cleaned_df)
    generate_eda_figures(cleaned_df)
    generate_workflow_diagram()
    print(f"\nAll 6 figures (workflow + 5 EDA) saved successfully to {WORKSPACE_FIG_DIR}.")
