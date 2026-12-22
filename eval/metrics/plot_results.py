#!/usr/bin/env python3
"""Render thesis figures from saved metric CSVs; never run metric evaluation.

Usage: python3 eval/metrics/plot_results.py
Requires only matplotlib, numpy, pandas and Pillow (already in the plotting stack).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import textwrap

# Keep Matplotlib's cache writable in headless/sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "charaktiras-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullLocator, PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = REPO_ROOT / "output" / "metrics"
ATTRIBUTES = [
    "education_history", "skills_and_interests", "weaknesses_and_challenges",
    "work_experience", "hobbies", "learning_style_and_preferences",
    "family_and_background", "persona_stub",
]
LABELS = {
    "education_history": "Education history",
    "skills_and_interests": "Skills and interests",
    "weaknesses_and_challenges": "Weaknesses and challenges",
    "work_experience": "Work experience",
    "hobbies": "Hobbies",
    "learning_style_and_preferences": "Learning style and preferences",
    "family_and_background": "Family and background",
    "persona_stub": "Persona stub",
    "country": "Country", "isced_code": "Field of education (ISCED)", "grades": "Grades",
}
# Okabe–Ito colors, with shape encodings where series share an axis.
PALETTE = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9", "#444444", "#807328"]
COLORS = dict(zip(ATTRIBUTES, PALETTE))
FILES = {
    "fidelity": "distributional_fidelity_results.csv",
    "structured": "structured_diversity_results.csv",
    "diversity": "free_text_diversity_results.csv",
    "duplicates": "free_text_duplicate_results.csv",
    "examples": "free_text_duplicate_examples.csv",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "medium", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B1B8BF", "axes.linewidth": 0.65,
        "axes.labelcolor": "#26313B", "text.color": "#26313B",
        "xtick.color": "#52606B", "ytick.color": "#52606B",
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "grid.color": "#DFE4E8", "grid.linewidth": 0.55,
        "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4,
        "legend.frameon": False, "legend.fontsize": 8,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def short_n(value, _position=None) -> str:
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def size_axis(ax, sizes) -> None:
    ax.set_xscale("log")
    lo, hi = min(sizes), max(sizes)
    ticks = [v for v in (100, 1000, 10000, 100000, 1000000) if lo <= v <= hi]
    ax.set_xticks(ticks or sorted(set(sizes)))
    ax.xaxis.set_major_formatter(FuncFormatter(short_n))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="both", which="major")
    ax.margins(x=0.04)


def panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter})  {title}", loc="left", pad=10)


def latest(frame: pd.DataFrame) -> pd.DataFrame:
    subset = frame[frame.n == frame.n.max()].set_index("attribute")
    if set(subset.index) != set(ATTRIBUTES):
        raise ValueError("The largest prefix must contain all eight text attributes.")
    return subset.loc[ATTRIBUTES]


def fixed_value(frame, column):
    values = frame[column].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"Expected one {column}; found {values.tolist()}. Split this evaluation before plotting.")
    return values[0]


def load_data(directory: Path, run_id: str):
    data = {}
    for key, filename in FILES.items():
        frame = pd.read_csv(directory / filename, dtype={"run_id": str})
        frame = frame[frame.run_id == run_id].copy()
        if frame.empty:
            raise ValueError(f"No rows for run_id={run_id!r} in {filename}")
        keys = ["n", "signature_type"] if key == "structured" else ["n", "attribute"]
        if key == "fidelity":
            keys.append("source")
        if key == "examples":
            keys.append("rank")
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate measurement keys in {filename}: {keys}")
        if (frame.n <= 0).any():
            raise ValueError(f"Nonpositive evaluation size in {filename}")
        data[key] = frame.sort_values(keys)
    for key in ("diversity", "duplicates", "examples"):
        if set(data[key].attribute) != set(ATTRIBUTES):
            raise ValueError(f"Unexpected text attributes in {FILES[key]}")
    for key in ("diversity", "duplicates"):
        fixed_value(data[key], "sample_size")
        fixed_value(data[key], "repetition_count")
    fixed_value(data["duplicates"], "similarity_threshold")
    return data


class Exporter:
    def __init__(self, output: Path, formats: list[str], dpi: int, pdf: PdfPages):
        self.output, self.formats, self.dpi, self.pdf = output, formats, dpi, pdf
        self.figures = []

    def save(self, fig, name: str, title: str, caption: str, sources: list[str]):
        # Fixed physical sizes preserve consistent typography in thesis layouts.
        fig.canvas.draw()
        for extension in self.formats:
            fig.savefig(self.output / f"{name}.{extension}", dpi=self.dpi)
        self.pdf.savefig(fig)
        self.figures.append({"name": name, "title": title, "caption": caption, "sources": sources})
        plt.close(fig)
        print(f"Rendered {name}")


def plot_fidelity(frame, export):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True, layout="constrained")
    identical = True
    for i, (ax, attribute) in enumerate(zip(axes, ["country", "isced_code", "grades"])):
        rows = frame[frame.attribute == attribute]
        pivot = rows.pivot(index="n", columns="source", values="jsd")
        identical &= pivot.sampled_prior.equals(pivot.parsed_persona)
        for source, color, marker, linestyle, ms in [
            ("sampled_prior", PALETTE[0], "o", "-", 5.5),
            ("parsed_persona", PALETTE[2], "+", "--", 5),
        ]:
            group = rows[rows.source == source]
            ax.plot(group.n, group.jsd, color=color, marker=marker, linestyle=linestyle,
                    markersize=ms, markerfacecolor="white", markeredgewidth=1,
                    label="Sampled prior" if source == "sampled_prior" else "Parsed persona")
        size_axis(ax, rows.n)
        if (frame.jsd > 0).all():
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        panel_title(ax, chr(97+i), LABELS[attribute].replace("Field of education (ISCED)", "ISCED field"))
        ax.set_xlabel("Prefix size, $n$")
    axes[0].set_ylabel("Jensen–Shannon divergence (nats)")
    axes[0].legend(loc="lower left", fontsize=7)
    if identical:
        axes[-1].text(0.97, 0.98, "Sources coincide\nat every size", transform=axes[-1].transAxes,
                      ha="right", va="top", fontsize=7, color="#52606B")
    export.save(fig, "01_distributional_fidelity", "Distributional fidelity",
                "Jensen–Shannon divergence between target and observed distributions for country, ISCED field, "
                "and grades across pooled dataset prefixes. Natural logarithms give units of nats; lower is better. "
                "Country uses the uniform configured country target; ISCED uses the country-weighted conditional "
                "target for each prefix; grades use the configured grade probabilities. Grade observations are "
                "course grades, so their count can exceed the number of personas. "
                + ("Sampled-prior and parsed-persona values coincide at every plotted size. " if identical else "")
                + "No uncertainty estimates are provided in this CSV.", [FILES["fidelity"]])


def plot_structured(frame, export):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    signatures = [("full", PALETTE[0], "o"), ("contextual", PALETTE[1], "s"), ("competency", PALETTE[2], "^")]
    for i, (ax, q) in enumerate(zip(axes, [0, 1])):
        for signature, color, marker in signatures:
            rows = frame[frame.signature_type == signature].sort_values("n")
            mean, sd = rows[f"q{q}_hill_mean"], rows[f"q{q}_hill_std"]
            ax.plot(rows.n, mean, color=color, marker=marker, label=signature.capitalize())
            # Missing SD at the full dataset stays missing: do not invent an interval.
            ax.fill_between(rows.n, (mean-sd).clip(lower=1e-12), mean+sd, color=color, alpha=0.15)
        ax.plot(sorted(frame.n.unique()), sorted(frame.n.unique()), ":", color="#8A949C", lw=1, label="$D=n$")
        size_axis(ax, frame.n)
        ax.set_yscale("log")
        ax.set_xlabel("Sample size, $n$")
        ax.set_ylabel("Effective number of signatures")
        panel_title(ax, chr(97+i), "Richness ($q=0$)" if q == 0 else "Shannon diversity ($q=1$)")
    axes[0].legend(loc="upper left", fontsize=7)
    export.save(fig, "02_structured_diversity", "Structured diversity",
                "Hill diversity of full, contextual and competency signatures. Order q=0 counts distinct signatures; "
                "q=1 is the exponential of Shannon entropy. Both axes are logarithmic. Shading shows mean ± one "
                "sample standard deviation across the saved uniform samples without replacement, not a confidence "
                "interval. The full-dataset endpoint is a single evaluation with no reported SD. The dotted D=n "
                "reference denotes one distinct, equally frequent signature per persona. Incomplete signatures "
                "are excluded by the metric; their counts remain available in the source CSV.", [FILES["structured"]])


def small_multiples(frame, export, *, mean, low, high, name, title, ylabel, caption, source, percent=False):
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 7.7), sharex=True, sharey=True, layout="constrained")
    for i, (ax, attribute) in enumerate(zip(axes.flat, ATTRIBUTES)):
        rows = frame[frame.attribute == attribute].sort_values("n")
        ax.fill_between(rows.n, rows[low], rows[high], color=COLORS[attribute], alpha=0.17, linewidth=0)
        ax.plot(rows.n, rows[mean], "o-", color=COLORS[attribute], lw=1.4, ms=3.5)
        size_axis(ax, rows.n)
        panel_title(ax, chr(97+i), textwrap.fill(LABELS[attribute], 34))
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if i >= 6:
            ax.set_xlabel("Prefix size, $n$")
    lower = 0 if percent else max(0, frame[low].min() - 0.7)
    axes[0, 0].set_ylim(lower, frame[high].max() * (1.08 if percent else 1.03))
    fig.supylabel(ylabel, fontsize=10)
    export.save(fig, name, title, caption, [FILES[source]])


def plot_vendi_summary(frame, export, sampling_note):
    rows = latest(frame).sort_values("vendi_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.7), layout="constrained")
    for y, (attribute, row) in enumerate(rows.iterrows()):
        ax.errorbar(row.vendi_mean, y,
                    xerr=[[row.vendi_mean-row.ci95_low], [row.ci95_high-row.vendi_mean]],
                    fmt="o", color=COLORS[attribute], capsize=3, ms=5)
        ax.annotate(f"{row.vendi_mean:.2f}", (row.ci95_high, y), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [LABELS[a] for a in rows.index])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlim(max(0, rows.ci95_low.min()-1), rows.ci95_high.max()+2)
    ax.set_xlabel("Vendi score (mean and reported 95% CI)")
    ax.set_title(f"Semantic diversity at $n={int(frame.n.max()):,}$", loc="left", pad=12)
    export.save(fig, "04_semantic_diversity_comparison", "Semantic diversity at the largest prefix",
                "Vendi scores at the largest available prefix, ordered by mean. Points are means and horizontal "
                "intervals are the 95% intervals reported in the CSV. Higher scores indicate greater semantic "
                "diversity under the metric's embedding kernel. " + sampling_note, [FILES["diversity"]])


def heatmap(ax, matrix, *, cmap, vmin, vmax, fmt, percent=False):
    im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(matrix.columns)), [short_n(v) for v in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [LABELS.get(a, a) for a in matrix.index])
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (y, x), value in np.ndenumerate(matrix.to_numpy()):
        if not np.isfinite(value):
            continue
        # Choose contrast from the actual background luminance.
        r, g, b, _ = im.cmap(im.norm(value))
        ink = "white" if 0.2126*r + 0.7152*g + 0.0722*b < 0.51 else "#26313B"
        ax.text(x, y, format(value * (100 if percent else 1), fmt), ha="center", va="center", color=ink, fontsize=7)
    ax.set_xlabel("Dataset size")
    return im


def matrix_for(frame, column):
    return frame.pivot(index="attribute", columns="n", values=column).reindex(ATTRIBUTES).sort_index(axis=1)


def plot_exact(frame, export):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.6), layout="constrained")
    columns = ["exact_duplicate_instance_rate", "exact_duplicate_excess_rate"]
    maximum = frame[columns].max().max()
    for ax, column, letter, title in zip(axes, columns, "ab", ["Texts belonging to duplicate groups", "Redundant copies beyond the first"]):
        im = heatmap(ax, matrix_for(frame, column), cmap="Blues", vmin=0, vmax=max(maximum, 0.001), fmt=".2f", percent=True)
        panel_title(ax, letter, title)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
    cb.set_label("Share of valid texts")
    export.save(fig, "06_exact_duplicates", "Exact duplicates across dataset prefixes",
                "Exact duplicate rates computed over every valid text in each prefix. Cells show percentages. "
                "Panel (a) counts all texts belonging to a duplicate group, including its first member. Panel (b) "
                "counts only redundant copies: (valid texts − unique texts) / valid texts. Matching is case-insensitive "
                "after whitespace normalization. The panels share one color scale; columns are discrete prefix "
                "sizes with equal visual spacing. These are complete-prefix counts, so no sampling intervals are shown.", [FILES["duplicates"]])


def plot_duplicate_summary(frame, export, sampling_note):
    rows = latest(frame)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.3), sharey=True, layout="constrained")
    for y, (attribute, row) in enumerate(rows.iterrows()):
        color = COLORS[attribute]
        axes[0].plot(row.exact_duplicate_instance_rate, y, "o", color=color, ms=4)
        axes[1].errorbar(row.near_duplicate_rate_mean, y,
                        xerr=[[row.near_duplicate_rate_mean-row.near_duplicate_ci95_low],
                              [row.near_duplicate_ci95_high-row.near_duplicate_rate_mean]],
                        fmt="o", color=color, capsize=2, ms=4)
        axes[2].errorbar(row.nearest_similarity_mean, y, xerr=row.nearest_similarity_std,
                        fmt="o", color=color, capsize=2, ms=4)
    axes[0].set_yticks(range(len(rows)), [textwrap.fill(LABELS[a], 23) for a in rows.index])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x")
        ax.margins(y=0.1)
        ax.xaxis.set_major_locator(MaxNLocator(3))
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.set_xlim(left=-0.001)
    for ax, letter, title in zip(axes, "abc", ["Exact duplicates", "Near duplicates", "Nearest neighbor"]):
        panel_title(ax, letter, title)
    axes[0].set_xlabel("Complete prefix")
    axes[1].set_xlabel("Mean and 95% CI")
    axes[2].set_xlabel("Cosine mean ± SD")
    export.save(fig, "07_duplicate_comparison", "Duplicate metrics at the largest prefix",
                f"Duplicate metrics at n={int(frame.n.max()):,}. Panel (a) shows the share of valid texts "
                "belonging to an exact duplicate group, including each group's first member, over the complete prefix. "
                "Near-duplicate rates measure the fraction of sampled texts with at least one neighbor "
                "at or above the cosine threshold within the same sample; bars show reported 95% intervals. "
                "Nearest-neighbor similarities show the mean of per-repetition means ± their sample SD, not the "
                "spread of individual text similarities. Exact and near-duplicate estimates have different comparison "
                "pools and should not be treated as nested prevalence estimates. " + sampling_note, [FILES["duplicates"]])


def plot_nearest(frame, export, sampling_note):
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    values = frame.nearest_similarity_mean
    vmin, vmax = np.floor(values.min()*20)/20, np.ceil(values.max()*20)/20
    im = heatmap(ax, matrix_for(frame, "nearest_similarity_mean"), cmap="cividis", vmin=vmin, vmax=max(vmax, vmin+0.05), fmt=".2f")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025, label="Cosine similarity")
    export.save(fig, "08_nearest_neighbor_similarity", "Nearest-neighbor similarity across prefixes",
                "Mean nearest-neighbor cosine similarity for each text attribute and prefix. Each cell is the CSV "
                "mean across repetition-level means. The color scale spans the observed range rounded outward "
                "to multiples of 0.05, as shown by the color bar. Cells are annotated to two decimal "
                "places; exact values and across-repetition SDs remain in the source CSV. " + sampling_note, [FILES["duplicates"]])


def plot_examples(examples, duplicates, export):
    threshold = float(fixed_value(duplicates, "similarity_threshold"))
    maximum = examples.groupby(["attribute", "n"], as_index=False).similarity.max()
    rows = examples[examples.n == examples.n.max()]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.7), layout="constrained")
    vmin = np.floor(maximum.similarity.min()*20)/20
    im = heatmap(axes[0], matrix_for(maximum, "similarity"), cmap="cividis", vmin=vmin, vmax=1, fmt=".2f")
    panel_title(axes[0], "a", "Highest saved example similarity")
    fig.colorbar(im, ax=axes[0], fraction=0.025, pad=0.025, label="Cosine similarity")
    ranks = sorted(rows["rank"].unique())
    offsets = dict(zip(ranks, np.linspace(-0.2, 0.2, len(ranks))))
    for y, attribute in enumerate(ATTRIBUTES):
        for row in rows[rows.attribute == attribute].itertuples():
            axes[1].plot(row.similarity, y+offsets[row.rank], "o", color=COLORS[attribute],
                         mfc=COLORS[attribute] if row.similarity >= threshold else "white", ms=4.5)
    axes[1].axvline(threshold, color="#69747E", linestyle="--", linewidth=1)
    axes[1].set_yticks(range(len(ATTRIBUTES)), [LABELS[a] for a in ATTRIBUTES])
    axes[1].invert_yaxis()
    axes[1].set_xlim(max(-1, rows.similarity.min()-0.02), 1.015)
    axes[1].set_xlabel("Cosine similarity of selected text pairs")
    axes[1].xaxis.set_major_locator(MultipleLocator(0.05))
    axes[1].grid(axis="x")
    panel_title(axes[1], "b", f"Saved examples at $n={int(examples.n.max()):,}$")
    handles = [Line2D([], [], color="#69747E", ls="--", label=f"Threshold = {threshold:g}"),
               Line2D([], [], color="#52606B", marker="o", ls="", label="At or above threshold"),
               Line2D([], [], color="#52606B", marker="o", mfc="white", ls="", label="Below threshold")]
    axes[1].legend(handles=handles, loc="lower right", fontsize=6.5)
    export.save(fig, "09_duplicate_examples", "Selected high-similarity text pairs",
                "Panel (a) shows the highest similarity among saved example pairs at each prefix, with a color "
                "scale from the observed minimum rounded down to a multiple of 0.05 up to 1. Panel (b) shows "
                "every saved pair at the largest prefix; small vertical offsets separate ranks. Filled points meet "
                f"the near-duplicate threshold of {threshold:g}. These examples are selected high-similarity pairs "
                "among nearest-neighbor candidates encountered during subsampling. They are neither a random pair "
                "sample nor an exhaustive search of the complete prefix; maxima describe only the saved examples. "
                "They must not be interpreted as a population similarity distribution or duplicate prevalence.",
                [FILES["examples"], FILES["duplicates"]])


def documentation(export, input_dir, run_id):
    manifest = {
        "run_id": run_id, "dpi": export.dpi, "formats": export.formats,
        "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "inputs": {name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest() for name in FILES.values()},
        "figures": export.figures,
    }
    (export.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    lines = [
        "# Thesis metric figures", "",
        f"Run `{run_id}`. [Combined PDF](all_figures.pdf) · "
        "[Captions, source CSVs, input hashes, and library versions](manifest.json)", "",
        "From the repository root, run `python3 eval/metrics/plot_results.py` to rebuild from the five saved "
        "metric CSVs. Use `--run-id`, `--input-dir`, and `--output-dir` to select other data or destinations. "
        "`--formats` selects individual exports and `--dpi` controls raster resolution.", "",
        "Structured diversity samples from the whole pool at each size. The other curves use nested prefixes. "
        "Semantic 95% intervals describe repeated subsampling within each prefix. Exact duplicate rates use "
        "every nonblank text in the prefix.", "",
    ]
    if "png" in export.formats:
        lines += [f"[Contact sheet](contact_sheet.png) · PNG exports at {export.dpi} dpi", ""]
    lines += ["| Figure | Files |", "|---|---|"]
    latex = ["% Requires \\usepackage{graphicx}; compile from the repository root or adjust paths."]
    for entry in export.figures:
        name = entry["name"]
        links = " · ".join(f"[{fmt.upper()}]({name}.{fmt})" for fmt in export.formats)
        lines.append(f"| {entry['title']} | {links} |")
        try:
            pdf_path = (export.output / f"{name}.pdf").resolve().relative_to(REPO_ROOT)
        except ValueError:
            pdf_path = export.output / f"{name}.pdf"
        if "pdf" in export.formats:
            latex += ["\\begin{figure}[tbp]", "  \\centering", f"  \\includegraphics[width=\\linewidth]{{{pdf_path.as_posix()}}}",
                      f"  \\caption{{{entry['title']}.}} % Expand with the caption in manifest.json.",
                      f"  \\label{{fig:{name.replace('_', '-')}}}", "\\end{figure}", ""]
    (export.output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (export.output / "figures.tex").write_text("\n".join(latex)+"\n", encoding="utf-8")
    if "png" in export.formats:
        width, height = 600, 680
        sheet = Image.new("RGB", (width*3, height*3), "#EEF1F4")
        draw = ImageDraw.Draw(sheet)
        for i, entry in enumerate(export.figures):
            with Image.open(export.output / f"{entry['name']}.png") as source:
                preview = source.convert("RGB")
            preview.thumbnail((width-28, height-52), Image.Resampling.LANCZOS)
            x, y = (i % 3)*width, (i // 3)*height
            sheet.paste(preview, (x+(width-preview.width)//2, y+30+(height-52-preview.height)//2))
            draw.text((x+15, y+12), entry["name"], fill="#26313B")
        sheet.save(export.output / "contact_sheet.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--output-dir", type=Path, default=METRICS_DIR / "figures")
    parser.add_argument("--run-id", default="all")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--formats", nargs="+", choices=["pdf", "svg", "png"], default=["pdf", "svg", "png"])
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    data = load_data(args.input_dir, args.run_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    diversity, duplicates = data["diversity"], data["duplicates"]
    def sampling_note(frame):
        return (f"Each prefix uses {int(fixed_value(frame, 'repetition_count'))} repetitions of "
                f"{int(fixed_value(frame, 'sample_size'))} texts sampled without replacement per repetition. "
                "Intervals describe subsampling of a fixed dataset, not uncertainty across generation runs.")
    with PdfPages(args.output_dir / "all_figures.pdf", metadata={"Title": "Persona evaluation figures", "Author": ""}) as pdf:
        export = Exporter(args.output_dir, args.formats, args.dpi, pdf)
        plot_fidelity(data["fidelity"], export)
        plot_structured(data["structured"], export)
        small_multiples(diversity, export, mean="vendi_mean", low="ci95_low", high="ci95_high",
                        name="03_semantic_diversity", title="Semantic diversity across prefixes",
                        ylabel="Vendi score", source="diversity",
                        caption="Mean Vendi score across prefixes for eight free-text attributes. All panels share "
                        "the same y-axis scale; shading is the 95% interval reported in the CSV. Higher scores indicate "
                        "greater semantic diversity under the embedding kernel. " + sampling_note(diversity))
        plot_vendi_summary(diversity, export, sampling_note(diversity))
        threshold = fixed_value(duplicates, "similarity_threshold")
        small_multiples(duplicates, export, mean="near_duplicate_rate_mean", low="near_duplicate_ci95_low",
                        high="near_duplicate_ci95_high", name="05_near_duplicates", title="Near duplicates across prefixes",
                        ylabel=f"Near-duplicate rate (cosine similarity ≥ {threshold:g})", source="duplicates", percent=True,
                        caption="Fraction of sampled texts with at least one near neighbor within the same sample, "
                        f"using cosine similarity ≥ {threshold:g}. Points are repetition means; shading is the reported "
                        "95% interval. All panels share one percentage scale. " + sampling_note(duplicates))
        plot_exact(duplicates, export)
        plot_duplicate_summary(duplicates, export, sampling_note(duplicates))
        plot_nearest(duplicates, export, sampling_note(duplicates))
        plot_examples(data["examples"], duplicates, export)
    documentation(export, args.input_dir, args.run_id)
    print(f"Saved {len(export.figures)} figures and documentation to {args.output_dir}")


if __name__ == "__main__":
    main()
