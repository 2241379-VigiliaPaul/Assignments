import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

DATA_DIR = Path(".")
RAW_DIR = DATA_DIR / "Dataset" / "raw"
PROC_DIR = DATA_DIR / "Dataset" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

raw_path = RAW_DIR / "final_merged_data_sorted.csv"
raw_df = pd.read_csv(raw_path)
print(f"Raw dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]} cols")

# Normalize crop labels (take first crop, map non-standard names)
def normalize_crop(value: str) -> str:
    if pd.isna(value):
        return None
    name = str(value).strip().lower().split(",")[0].strip()
    mapping = {
        "brocolli": "broccoli",
        "green_ice": "lettuce",
        "custom_green_ice": "lettuce",
        "custom_iceberg": "lettuce",
        "custom_ice_berg": "lettuce",
        "custom_iceberg_lettuce": "lettuce",
        "custom_follow_through": "lettuce",
        "custom_chinese": "pechay",
        "custom_chinese_cabbage": "pechay",
        "custom_pole_beans": "beans",
    }
    return mapping.get(name, name)

raw_df["crop_base"] = raw_df["crops"].apply(normalize_crop)

# Keep columns for modeling and referencing
keep_cols = ["uuid", "latitude", "longitude", "municipality",
            "barangay", "farm_name", "crops", "crop_base",
            "ph", "n", "p", "k"]
keep_cols = [c for c in keep_cols if c in raw_df.columns]
cleaned_df = raw_df[keep_cols].copy()

# Ensure numeric
for col in ["ph", "n", "p", "k"]:
    if col in cleaned_df.columns:
        cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")

# Drop rows without a crop label
cleaned_df = cleaned_df[cleaned_df["crop_base"].notna()].copy()

print(f"Cleaned dataset: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} cols")
print(f"Unique crops: {cleaned_df['crop_base'].nunique()}")
print(cleaned_df["crop_base"].value_counts())

# Features for clustering
feature_cols = ["n", "p", "k", "ph"]
available = [c for c in feature_cols if c in cleaned_df.columns]
feature_cols = [c for c in available if cleaned_df[c].nunique(dropna=True) > 1]
print(f"Clustering features: {feature_cols}")

data = cleaned_df[feature_cols].rename(columns={"ph": "pH"}).copy()
print("\nSoil summary before cleanup:")
print(data.describe().round(4))

# Quick boxplot check
plt.figure(figsize=(12, 6))
for i, col in enumerate(data.columns):
    plt.subplot(2, 2, i + 1)
    sns.boxplot(y=data[col])
    plt.title(f"Box plot of {col}")
plt.tight_layout()
plt.show()

# Remove outliers using IQR, then drop NaNs
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
mask = ~((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).any(axis=1)
data_clean = data.loc[mask].copy().dropna()

print(f"Before cleanup: {data.shape[0]} rows")
print(f"After IQR + dropna: {data_clean.shape[0]} rows")
print(f"Removed: {data.shape[0] - data_clean.shape[0]} rows")

# Keep matching indices for later reference
cleaned_df = cleaned_df.loc[data_clean.index].copy()

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_clean)
data_scaled = pd.DataFrame(data_scaled, columns=data_clean.columns, index=data_clean.index)
print("Scaled data (first 5 rows):")
print(data_scaled.head())

# Elbow method
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=42)
    km.fit(data_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(10, 4))
plt.plot(range(1, 11), wcss, marker="o", linestyle="--")
plt.title("Elbow Method")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS")
plt.show()

# Silhouette method for k=2..10
k_values = list(range(2, 11))
sil_scores = []
for k in k_values:
    km = KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=42)
    labels = km.fit_predict(data_scaled)
    sil_scores.append(silhouette_score(data_scaled, labels))

plt.figure(figsize=(10, 4))
plt.plot(k_values, sil_scores, marker="o", linestyle="--")
plt.title("Silhouette Score Method")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.show()

sil_df = pd.DataFrame({"k": k_values, "silhouette": sil_scores}).round(4)
print(sil_df)

best_k = k_values[int(np.argmax(sil_scores))]
print(f"Recommended k (max silhouette): {best_k} (score={max(sil_scores):.4f})")

optimal_k = best_k
kmeans = KMeans(n_clusters=optimal_k, init="k-means++", max_iter=300, n_init=10, random_state=42)
clusters = kmeans.fit_predict(data_scaled)

# Attach cluster labels
data_clean["Treatment_Zone"] = clusters
cleaned_df["Treatment_Zone"] = clusters

print(f"Samples per treatment zone:")
print(data_clean["Treatment_Zone"].value_counts().sort_index())

# Centroids back in original units
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroids_df = pd.DataFrame(centroids, columns=data_clean.columns[:-1])

def jitter(arr, amount=0.08):
    return arr + np.random.uniform(-amount, amount, size=arr.shape)

plot_data = data_clean.copy()
x_col, y_col = data_clean.columns[0], data_clean.columns[1]  # n, p

plt.figure(figsize=(16, 6))

# ---- Left: p vs n ----
plt.subplot(1, 2, 1)
palette = sns.color_palette("viridis", n_colors=optimal_k)
for zone in np.sort(plot_data["Treatment_Zone"].unique()):
    sub = plot_data[plot_data["Treatment_Zone"] == zone]
    plt.scatter(
        jitter(sub[x_col].values), jitter(sub[y_col].values),
        s=40, alpha=0.6, color=palette[zone], label=f"Zone {zone}",
        edgecolors="white", linewidth=0.3
    )
plt.scatter(
    centroids_df[x_col], centroids_df[y_col],
    s=300, c="red", marker="X", label="Centroids", edgecolors="black", linewidth=1.5
)
plt.xlabel(x_col.upper())
plt.ylabel(y_col.upper())
plt.title(f"Clusters: {y_col.upper()} vs {x_col.upper()} (with jitter)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

# ---- Right: k vs p ----
plt.subplot(1, 2, 2)
z_col = data_clean.columns[2]  # k
for zone in np.sort(plot_data["Treatment_Zone"].unique()):
    sub = plot_data[plot_data["Treatment_Zone"] == zone]
    plt.scatter(
        jitter(sub[y_col].values), jitter(sub[z_col].values),
        s=40, alpha=0.6, color=palette[zone], label=f"Zone {zone}",
        edgecolors="white", linewidth=0.3
    )
plt.scatter(
    centroids_df[y_col], centroids_df[z_col],
    s=300, c="red", marker="X", label="Centroids", edgecolors="black", linewidth=1.5
)
plt.xlabel(y_col.upper())
plt.ylabel(z_col.upper())
plt.title(f"Clusters: {z_col.upper()} vs {y_col.upper()} (with jitter)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

plt.tight_layout()
plt.show()

centroids_rounded = centroids_df.round(4)
centroids_rounded.index.name = "Treatment_Zone"
print("Cluster centroids (original units):")
print(centroids_rounded)

centroids_rounded.to_csv(PROC_DIR / "treatment_zone_centroids.csv")
print("Saved → Dataset/processed/treatment_zone_centroids.csv")

baseline = pd.read_csv(PROC_DIR / "baseline_crop_targets.csv")
print("Baseline targets:")
print(baseline)

# Merge
merged = cleaned_df.merge(baseline, left_on="crop_base", right_on="crop", how="left")

# Soil NPK from the cleaned data (zone-level)
# Use zone centroids as representative soil values
zone_soil = centroids_df.copy()

# For each zone, get the unique crop(s) present
print("Crops found per treatment zone:")
for zone in sorted(merged["Treatment_Zone"].unique()):
    crops = merged.loc[merged["Treatment_Zone"] == zone, "crop_base"].dropna().unique()
    print(f"  Zone {zone}: {list(crops)}")

rows = []
for zone in sorted(zone_soil.index):
    soil_n = zone_soil.loc[zone, "n"]
    soil_p = zone_soil.loc[zone, "p"]
    soil_k = zone_soil.loc[zone, "k"]
    zone_crops = merged[merged["Treatment_Zone"] == zone]["crop_base"].unique()
    for crop in zone_crops:
        b = baseline[baseline["crop"] == crop]
        if b.empty:
            continue
        t_n, t_p, t_k = b.iloc[0][["target_n", "target_p", "target_k"]].astype(float)
        rows.append({
            "Treatment_Zone": zone,
            "crop": crop,
            "soil_n": round(soil_n, 4),
            "soil_p": round(soil_p, 4),
            "soil_k": round(soil_k, 4),
            "target_n": t_n,
            "target_p": t_p,
            "target_k": t_k,
            "deficit_n": round(max(t_n - soil_n, 0), 2),
            "deficit_p": round(max(t_p - soil_p, 0), 2),
            "deficit_k": round(max(t_k - soil_k, 0), 2),
        })

deficit_df = pd.DataFrame(rows)
print(f"Zone-crop combinations with valid targets: {len(deficit_df)}")
print(deficit_df)

fertilizers = pd.read_csv(PROC_DIR / "fertilizer_products.csv")
print("Available fertilizers:")
print(fertilizers)

def best_fertilizer_combo(def_n, def_p, def_k):
    """Given N-P-K deficiencies (kg/ha), find the best fertilizer combination."""
    if np.isnan(def_n) or np.isnan(def_p) or np.isnan(def_k):
        return None

    def make_combo(name, dap, urea, mop, fert14):
        supply_n = dap * 0.18 + urea * 0.46 + fert14 * 0.14
        supply_p = dap * 0.46 + fert14 * 0.14
        supply_k = mop * 0.60 + fert14 * 0.14
        gap = abs(def_n - supply_n) + abs(def_p - supply_p) + abs(def_k - supply_k)
        total_kg = dap + urea + mop + fert14
        return {
            "combo": name,
            "dap_kg_ha": round(dap, 2),
            "urea_kg_ha": round(urea, 2),
            "mop_kg_ha": round(mop, 2),
            "14-14-14_kg_ha": round(fert14, 2),
            "total_kg_ha": round(total_kg, 2),
            "supply_n": round(supply_n, 2),
            "supply_p": round(supply_p, 2),
            "supply_k": round(supply_k, 2),
            "residual_gap": round(gap, 4),
        }

    candidates = []

    # 1) DAP + Urea + MOP
    dap = def_p / 0.46 if def_p > 0 else 0
    urea = max(def_n - dap * 0.18, 0) / 0.46 if def_n > 0 else 0
    mop = def_k / 0.60 if def_k > 0 else 0
    candidates.append(make_combo("DAP+Urea+MOP", dap, urea, mop, 0))

    # 2) DAP + Urea
    dap = def_p / 0.46 if def_p > 0 else 0
    urea = max(def_n - dap * 0.18, 0) / 0.46 if def_n > 0 else 0
    candidates.append(make_combo("DAP+Urea", dap, urea, 0, 0))

    # 3) DAP + MOP
    dap = def_p / 0.46 if def_p > 0 else 0
    mop = def_k / 0.60 if def_k > 0 else 0
    candidates.append(make_combo("DAP+MOP", dap, 0, mop, 0))

    # 4) Urea + MOP
    urea = def_n / 0.46 if def_n > 0 else 0
    mop = def_k / 0.60 if def_k > 0 else 0
    candidates.append(make_combo("Urea+MOP", 0, urea, mop, 0))

    # 5) DAP alone
    if def_p >= def_n / 0.18 * 0.46:
        dap = def_p / 0.46
    else:
        dap = def_n / 0.18
    candidates.append(make_combo("DAP", dap, 0, 0, 0))

    # 6) Urea alone
    candidates.append(make_combo("Urea", 0, def_n / 0.46 if def_n > 0 else 0, 0, 0))

    # 7) MOP alone
    candidates.append(make_combo("MOP", 0, 0, def_k / 0.60 if def_k > 0 else 0, 0))

    # 8) 14-14-14 alone
    ratios = []
    for d, r in [(def_n, 0.14), (def_p, 0.14), (def_k, 0.14)]:
        if d > 0:
            ratios.append(d / r)
    rate = max(ratios) if ratios else 0
    candidates.append(make_combo("14-14-14", 0, 0, 0, rate))

    # 9) 14-14-14 + Urea
    rate = max(def_p / 0.14 if def_p > 0 else 0, def_k / 0.14 if def_k > 0 else 0)
    extra_urea = max(def_n - rate * 0.14, 0) / 0.46 if def_n > 0 else 0
    candidates.append(make_combo("14-14-14+Urea", 0, extra_urea, 0, rate))

    candidates.sort(key=lambda c: (c["residual_gap"], c["total_kg_ha"]))
    return candidates[0]

rec_rows = []
for _, row in deficit_df.iterrows():
    result = best_fertilizer_combo(row["deficit_n"], row["deficit_p"], row["deficit_k"])
    if result is None:
        rec_rows.append({k: np.nan for k in [
            "combo", "dap_kg_ha", "urea_kg_ha", "mop_kg_ha",
            "14-14-14_kg_ha", "total_kg_ha", "residual_gap"
        ]})
    else:
        rec_rows.append(result)

rec_df = pd.DataFrame(rec_rows)
recommendations = pd.concat([deficit_df, rec_df], axis=1)
print(recommendations)

# Total fertilizer needed per treatment zone
plt.figure(figsize=(10, 5))
zone_totals = recommendations.groupby("Treatment_Zone")["total_kg_ha"].mean().sort_index()
colors = sns.color_palette("viridis", n_colors=len(zone_totals))
bars = plt.bar(zone_totals.index.astype(str), zone_totals.values, color=colors, edgecolor="black")
for bar, val in zip(bars, zone_totals.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
             f"{val:.0f}", ha="center", va="bottom", fontsize=9)
plt.title("Average Total Fertilizer Recommendation by Treatment Zone")
plt.xlabel("Treatment Zone")
plt.ylabel("Total kg/ha")
plt.show()

# Deficiencies by zone
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for i, (col, title) in enumerate(zip(
    ["deficit_n", "deficit_p", "deficit_k"],
    ["N Deficiency", "P Deficiency", "K Deficiency"]
)):
    for zone in sorted(recommendations["Treatment_Zone"].unique()):
        sub = recommendations[recommendations["Treatment_Zone"] == zone]
        axes[i].bar(zone, sub[col].mean(), color=colors[zone], edgecolor="black")
    axes[i].set_title(title)
    axes[i].set_xlabel("Treatment Zone")
    axes[i].set_ylabel("kg/ha")
plt.tight_layout()
plt.show()

# Fertilizer composition breakdown by zone (stacked bar)
stack_cols = ["dap_kg_ha", "urea_kg_ha", "mop_kg_ha"]
if "14-14-14_kg_ha" in recommendations.columns and recommendations["14-14-14_kg_ha"].sum() > 0:
    stack_cols.append("14-14-14_kg_ha")
summary_plot = recommendations.groupby("Treatment_Zone")[stack_cols].mean()
ax = summary_plot.plot(kind="bar", stacked=True, figsize=(10, 5),
                       color=["#e67e22", "#3498db", "#2ecc71", "#9b59b6"],
                       edgecolor="black")
plt.title("Average Fertilizer Composition by Treatment Zone")
plt.xlabel("Treatment Zone")
plt.ylabel("kg/ha")
plt.legend(title="Fertilizer")
plt.tight_layout()
plt.show()

out_path = PROC_DIR / "fertilizer_recommendations_full.csv"
recommendations.to_csv(out_path, index=False)
print(f"Exported → {out_path}")

centroids_rounded.to_csv(PROC_DIR / "treatment_zone_centroids.csv")
print("Exported centroids → Dataset/processed/treatment_zone_centroids.csv")
print("\nDone.")