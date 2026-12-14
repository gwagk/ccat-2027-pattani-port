import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import networkx as nx

from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering
from sklearn.manifold import MDS
from sklearn.metrics import adjusted_rand_score

garuda_paths = [f for f in fm.findSystemFonts() if "Garuda" in f]
if garuda_paths:
    fm.fontManager.addfont(garuda_paths[0])
    plt.rcParams["font.family"] = "Garuda"
else:
    plt.rcParams["font.sans-serif"] = ["Garuda", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EXCEL_FILE = "/home/gwagk/Desktop/ccat/CCAT_2027_Dimension_Subaru_Analysis_Pattani_Port.xlsx"
df = pd.read_excel(EXCEL_FILE, sheet_name="5_Master_94_Indicators", header=3)

df = df[pd.to_numeric(df["ลำดับ"], errors="coerce").notnull()].copy()
df["ลำดับ"] = df["ลำดับ"].astype(int)

df_eval = df[df["คะแนน (0-100 / NA)"] != "NA"].copy().reset_index(drop=True)
df_eval["score_num"] = pd.to_numeric(df_eval["คะแนน (0-100 / NA)"])

obj_lists = df_eval["อ็อบเจ็กต์ที่จับตามอง (Target Objects)"].apply(
    lambda x: [item.strip() for item in str(x).split(",")]
)

mlb = MultiLabelBinarizer()
X_obj = mlb.fit_transform(obj_lists)

ohe = OneHotEncoder(sparse_output=False)
X_dim = ohe.fit_transform(df_eval[["แกนมิติหลัก (Core Dimension)", "พาท"]])

X_features = np.hstack([X_dim * 1.5, X_obj * 1.0])

sim_matrix = cosine_similarity(X_features)
dist_matrix = np.clip(1.0 - sim_matrix, 0, 1)

model_cluster = AgglomerativeClustering(
    n_clusters=6, metric="precomputed", linkage="average"
)
df_eval["ML_Cluster_ID"] = model_cluster.fit_predict(dist_matrix)

ari_score = adjusted_rand_score(
    df_eval["กลุ่มดาวซินเนอร์จี (Subaru Cluster)"], df_eval["ML_Cluster_ID"]
)
print(f"Adjusted Rand Index: {ari_score:.4f}")

mds = MDS(
    n_components=2,
    dissimilarity="precomputed",
    random_state=42,
    normalized_stress="auto",
)
coords = mds.fit_transform(dist_matrix)
df_eval["x"] = coords[:, 0]
df_eval["y"] = coords[:, 1]

G = nx.Graph()
for idx, row in df_eval.iterrows():
    G.add_node(
        row["รหัสข้อ"],
        pos=(row["x"], row["y"]),
        score=row["score_num"],
        cluster=row["กลุ่มดาวซินเนอร์จี (Subaru Cluster)"],
    )

THRESHOLD = 0.72
for i in range(len(df_eval)):
    for j in range(i + 1, len(df_eval)):
        if sim_matrix[i, j] >= THRESHOLD:
            G.add_edge(
                df_eval.loc[i, "รหัสข้อ"],
                df_eval.loc[j, "รหัสข้อ"],
                weight=sim_matrix[i, j],
            )

fig, ax = plt.subplots(figsize=(15, 10), dpi=180)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

pos = nx.get_node_attributes(G, "pos")
nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#CBD5E1", width=0.8, alpha=0.65)

nodes_100 = [n for n, d in G.nodes(data=True) if d["score"] == 100]
nodes_50 = [n for n, d in G.nodes(data=True) if d["score"] == 50]

nx.draw_networkx_nodes(
    G, pos, nodelist=nodes_100, ax=ax,
    node_size=140, node_color="#1E3A8A", alpha=0.85, label="คะแนนเต็ม (100)"
)
nx.draw_networkx_nodes(
    G, pos, nodelist=nodes_50, ax=ax,
    node_size=340, node_color="#D97706", edgecolors="#7C2D12", linewidths=1.5,
    label="จุดปิด Gap: Partial (50)"
)

labels_gap = {n: n for n in nodes_50}
for n, (x_pt, y_pt) in pos.items():
    if n in labels_gap:
        ax.text(
            x_pt, y_pt + 0.032, n,
            fontsize=10, fontweight="bold", color="#9A3412",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FEF3C7", ec="#D97706", lw=0.8)
        )
    else:
        ax.text(
            x_pt, y_pt - 0.022, n,
            fontsize=7, color="#475569", ha="center", va="top"
        )

for cname, grp in df_eval.groupby("กลุ่มดาวซินเนอร์จี (Subaru Cluster)"):
    cx, cy = grp["x"].mean(), grp["y"].mean()
    short_title = cname.split("(")[0].strip()
    ax.text(
        cx, cy, f"[{short_title}]",
        fontsize=11, fontweight="bold", color="#0F172A",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E2E8F0", ec="#64748B", lw=1.0, alpha=0.9)
    )

ax.set_title(
    "แผนผังการเชื่อมโยงมิติ CCAT ด่านท่าเรือปัตตานี (Scikit-Learn MDS & Network Clustering)",
    fontsize=14, fontweight="bold", color="#0F172A", pad=16
)
ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=10)
ax.axis("off")

plt.tight_layout()
plt.savefig("CCAT_Subaru_Dimension_Mindmap.png", dpi=200)
df_eval.drop(columns=["x", "y"]).to_excel("CCAT_ML_Cluster_Result.xlsx", index=False)
print("สร้างไฟล์สำเร็จครบถ้วนแล้ว!")
