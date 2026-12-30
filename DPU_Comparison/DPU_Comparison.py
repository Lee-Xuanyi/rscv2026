#!/usr/bin/env python
# coding: utf-8

# In[1]:


import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path.cwd()

DPU_NAMES = ["B512", "B1600", "B2304", "B4096"]

SAVE_DIR = ROOT / "DPU_Comparison_Results"
SAVE_DIR.mkdir(exist_ok=True)

data = {}

for name in DPU_NAMES:

    path = (
        ROOT / name / "results" /
        f"{name}_performance_summary.csv"
    )

    with open(path, newline="") as f:
        row = next(csv.DictReader(f))

    data[name] = {
        k: float(v) if k != "DPU" else v
        for k, v in row.items()
    }

    print(name, "Loaded Successfully")


# In[2]:


COLORS = [
    "#78909C",
    "#42A5F5",
    "#26A69A",
    "#EF8354"
]

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "figure.dpi": 120
})

def get_values(key):
    return np.array([
        data[name][key]
        for name in DPU_NAMES
    ])

def save_show(filename):

    plt.tight_layout()

    plt.savefig(
        SAVE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# In[3]:


METRICS = [
    ("Preprocessing (ms)", "preprocess_ms_mean"),
    ("Graph Latency (ms)", "graph_ms_mean"),
    ("Runtime (ms)", "runtime_ms_mean"),
    ("Postprocessing (ms)", "postprocess_ms_mean"),
    ("E2E Latency (ms)", "e2e_ms_mean"),
    ("E2E P95 (ms)", "e2e_ms_p95"),
    ("E2E Std (ms)", "e2e_ms_std"),
    ("Graph FPS", "graph_fps"),
    ("E2E FPS", "e2e_fps"),
    ("Overlay Loading (ms)", "overlay_loading_ms"),
    ("Model Loading (ms)", "runtime_loading_ms")
]

table_data = []

for label, key in METRICS:

    table_data.append([
        label,
        *[f"{data[n][key]:.3f}" for n in DPU_NAMES]
    ])

fig, ax = plt.subplots(figsize=(13, 7))

ax.axis("off")

table = ax.table(
    cellText=table_data,
    colLabels=["Metric"] + DPU_NAMES,
    cellLoc="center",
    colWidths=[0.32, 0.17, 0.17, 0.17, 0.17],
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

for (r, c), cell in table.get_celld().items():

    if r == 0:
        cell.set_facecolor("#243447")
        cell.set_text_props(
            color="white", weight="bold"
        )

    elif r % 2 == 0:
        cell.set_facecolor("#EDF2F7")

ax.set_title(
    "DPU Performance Comparison",
    fontweight="bold"
)

save_show("Fig01_Performance_Table.png")

with open(
    SAVE_DIR / "DPU_Performance_Comparison.csv",
    "w", newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow(["Metric"] + DPU_NAMES)
    writer.writerows(table_data)


# In[4]:


def bar_plot(key, title, ylabel, filename):

    values = get_values(key)

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        DPU_NAMES,
        values,
        color=COLORS,
        width=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5
    )

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    save_show(filename)


bar_plot(
    "graph_ms_mean",
    "Graph Runner Latency Comparison",
    "Latency (ms)",
    "Fig02_Graph_Latency.png"
)


# In[5]:


bar_plot(
    "e2e_ms_mean",
    "End-to-End Latency Comparison",
    "Latency (ms)",
    "Fig03_E2E_Latency.png"
)


# In[6]:


x = np.arange(len(DPU_NAMES))

width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

b1 = ax.bar(
    x - width / 2,
    get_values("graph_fps"),
    width,
    label="Graph FPS",
    color="#42A5F5"
)

b2 = ax.bar(
    x + width / 2,
    get_values("e2e_fps"),
    width,
    label="End-to-End FPS",
    color="#26A69A"
)

ax.bar_label(b1, fmt="%.3f", padding=4)
ax.bar_label(b2, fmt="%.3f", padding=4)

ax.set_xticks(x)
ax.set_xticklabels(DPU_NAMES)

ax.set_ylabel("FPS")
ax.set_title("Inference Throughput Comparison")
ax.set_ylim(0, max(get_values("graph_fps")) * 1.25)

ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

save_show("Fig04_FPS_Comparison.png")


# In[7]:


pre = get_values("preprocess_ms_mean")
graph = get_values("graph_ms_mean")
runtime = get_values("runtime_ms_mean")
post = get_values("postprocess_ms_mean")

overhead = runtime - graph

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    DPU_NAMES, pre,
    label="Preprocessing",
    color="#42A5F5"
)

ax.bar(
    DPU_NAMES, graph,
    bottom=pre,
    label="Graph Runner",
    color="#EF8354"
)

ax.bar(
    DPU_NAMES, overhead,
    bottom=pre + graph,
    label="Runtime Overhead",
    color="#90A4AE"
)

ax.bar(
    DPU_NAMES, post,
    bottom=pre + graph + overhead,
    label="Postprocessing",
    color="#26A69A"
)

ax.set_ylabel("Latency (ms)")
ax.set_title("Inference Latency Breakdown")
ax.legend(loc="upper center", ncol=2)

ax.set_ylim(
    0, max(pre + runtime + post) * 1.25
)

ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

save_show("Fig05_Latency_Breakdown.png")


# In[8]:


total = pre + graph + overhead + post

fig, ax = plt.subplots(figsize=(10, 5))

bottom = np.zeros(4)

for values, label, color in [
    (pre, "Preprocessing", "#42A5F5"),
    (graph, "Graph Runner", "#EF8354"),
    (overhead, "Runtime Overhead", "#90A4AE"),
    (post, "Postprocessing", "#26A69A")
]:

    percent = values / total * 100

    ax.barh(
        DPU_NAMES,
        percent,
        left=bottom,
        label=label,
        color=color
    )

    for i, p in enumerate(percent):

        if p > 5:

            ax.text(
                bottom[i] + p / 2,
                i,
                f"{p:.2f}%",
                ha="center",
                va="center"
            )

    bottom += percent

ax.set_xlim(0, 100)
ax.set_xlabel("Latency Percentage (%)")
ax.set_title("Inference Time Distribution")
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2
)

save_show("Fig06_Latency_Percentage.png")


# In[9]:


fig, ax = plt.subplots(figsize=(10, 5))

b1 = ax.bar(
    x - width / 2,
    get_values("e2e_ms_mean"),
    width,
    label="Mean",
    color="#42A5F5"
)

b2 = ax.bar(
    x + width / 2,
    get_values("e2e_ms_p95"),
    width,
    label="P95",
    color="#EF8354"
)

ax.bar_label(b1, fmt="%.2f", padding=4)
ax.bar_label(b2, fmt="%.2f", padding=4)

ax.set_xticks(x)
ax.set_xticklabels(DPU_NAMES)

ax.set_ylabel("Latency (ms)")
ax.set_title("Mean and P95 Latency Comparison")
ax.set_ylim(
    0, max(get_values("e2e_ms_p95")) * 1.2
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save_show("Fig07_Mean_P95.png")


# In[10]:


bar_plot(
    "overlay_loading_ms",
    "FPGA Overlay Loading Time",
    "Loading Time (ms)",
    "Fig08_Overlay_Loading.png"
)


# In[11]:


bar_plot(
    "runtime_loading_ms",
    "Model Initialization Time",
    "Loading Time (ms)",
    "Fig09_Model_Loading.png"
)


# In[12]:


graph_latency = get_values("graph_ms_mean")
e2e_latency = get_values("e2e_ms_mean")

graph_speedup = graph_latency[0] / graph_latency
e2e_speedup = e2e_latency[0] / e2e_latency

fig, ax = plt.subplots(figsize=(10, 5))

b1 = ax.bar(
    x - width / 2,
    graph_speedup,
    width,
    label="Graph Speedup",
    color="#42A5F5"
)

b2 = ax.bar(
    x + width / 2,
    e2e_speedup,
    width,
    label="E2E Speedup",
    color="#26A69A"
)

ax.bar_label(b1, fmt="%.3fx", padding=4)
ax.bar_label(b2, fmt="%.3fx", padding=4)

ax.axhline(
    1,
    color="gray",
    linestyle="--",
    label="B512 Baseline"
)

ax.set_xticks(x)
ax.set_xticklabels(DPU_NAMES)

ax.set_ylabel("Speedup (×)")
ax.set_title("Relative Speedup over B512")

ax.set_ylim(
    0,
    max(graph_speedup.max(),
        e2e_speedup.max()) * 1.25
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save_show("Fig10_Speedup.png")


# In[13]:


raw_data = []

for name in DPU_NAMES:

    path = (
        ROOT / name / "results" /
        f"{name}_benchmark_raw.csv"
    )

    with open(path, newline="") as f:

        values = [
            float(row["e2e_ms"])
            for row in csv.DictReader(f)
        ]

    raw_data.append(values)

    print(name, "Samples:", len(values))

fig, ax = plt.subplots(figsize=(10, 5))

bp = ax.boxplot(
    raw_data,
    labels=DPU_NAMES,
    patch_artist=True,
    showmeans=True
)

for patch, color in zip(bp["boxes"], COLORS):
    patch.set_facecolor(color)

ax.set_ylabel("End-to-End Latency (ms)")
ax.set_title("Inference Latency Distribution")
ax.grid(axis="y", alpha=0.25)

save_show("Fig11_Latency_Boxplot.png")


# In[14]:


print("Output Directory:", SAVE_DIR.resolve())

for path in sorted(SAVE_DIR.iterdir()):
    print(path.name)


# In[ ]:




