"""Draws the research process diagram used in Chapter 3. Run: python src/08_method_diagram.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "03_research_process.png"

steps = [
    ("1. Data collection", "PhiUSIIL dataset from UCI\n235,795 websites"),
    ("2. Exploratory analysis", "Quality, balance,\ncorrelations"),
    ("3. Leakage audit", "Single-feature tests,\nsimple rules"),
    ("4. Preprocessing", "Remove duplicates, drop IDs,\nstratified 80:20 split"),
    ("5. Feature sets", "A: all   B: no URLSimilarityIndex\nC: URL-only   D: URL-only, no HTTPS"),
    ("6. Model training", "10 algorithms, random search,\n5-fold cross-validation"),
    ("7. Evaluation", "Test set metrics, time,\nFriedman and McNemar tests"),
    ("8. Explainability", "SHAP and LIME,\nagreement and speed"),
    ("9. Prototype and testing", "Streamlit app,\n62 automated tests"),
]

fig, ax = plt.subplots(figsize=(10, 7.2))
ax.set_xlim(0, 3)
ax.set_ylim(0, 3)
ax.axis("off")
colours = ["#DCE6F2", "#E2EFDA", "#FFF2CC"]
positions = [(c, 2 - r) for r in range(3) for c in (range(3) if r % 2 == 0 else range(2, -1, -1))]
for i, ((title, text), (cx, cy)) in enumerate(zip(steps, positions)):
    x, y = cx + 0.08, cy + 0.15
    ax.add_patch(FancyBboxPatch((x, y), 0.84, 0.7, boxstyle="round,pad=0.02",
                                fc=colours[i // 3], ec="#333333", lw=1.2))
    ax.text(x + 0.42, y + 0.5, title, ha="center", va="center", fontsize=11, weight="bold")
    ax.text(x + 0.42, y + 0.24, text, ha="center", va="center", fontsize=8.5)
    if i < len(steps) - 1:
        nx, ny = positions[i + 1]
        if ny == cy:  # same row: horizontal arrow
            start = (x + 0.86, y + 0.35) if nx > cx else (x - 0.02, y + 0.35)
            end = (nx + 0.06, y + 0.35) if nx > cx else (nx + 0.94, y + 0.35)
        else:         # next row: vertical arrow
            start, end = (x + 0.42, y - 0.02), (x + 0.42, ny + 0.87)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333333"))
ax.set_title("Research process followed in this project", fontsize=13, weight="bold")
fig.tight_layout()
fig.savefig(OUT, dpi=170)
print(f"Saved {OUT}")
