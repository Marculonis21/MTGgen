"""Statistics of a Snapshot's manifest: art dimensions, colors, types, layouts.

Reads `manifest.jsonl` only (never the images, never writing to it) and writes
`stats.json` and the figures to `<snapshot>/stats/`. The flow is one way:

    manifest records -> compute_stats -> dict -> stats.json, tables, figures

so the tables and figures only ever show what is in `stats.json`.
"""

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from mtggen.fetch import COLOR_ORDER, SNAPSHOT_DIR

SUBSETS = {
    "all": "all artworks",
    "excl_art_series": "excl. art_series",
}
RESOLUTIONS = [256, 320, 384, 448, 512, 640, 768]  # square training sizes to sweep
UPSCALE_TOLERANCE = 1.25
ASPECT_TOLERANCE = 0.05  # "within ±5%" of a common aspect ratio
ASPECT_RATIOS_SHOWN = 5
LONG_SIDES = [384, 512, 640, 768]  # for the non-square table
TOP_SUBTYPES = 30
SUPERTYPES = {"Basic", "Legendary", "Snow", "World", "Ongoing", "Elite", "Host"}
# The only subtype with a space in it; type lines separate subtypes by spaces alone.
MULTI_WORD_SUBTYPES = ("Time Lord",)

console = Console()


# ---------------------------------------------------------------- computing


def compute_stats(records: list[dict[str, Any]], snapshot_id: str) -> dict[str, Any]:
    """Everything the tables and figures show, as plain JSON-able data."""
    subsets = {
        "all": records,
        "excl_art_series": [r for r in records if r["layout"] != "art_series"],
    }
    return {
        "snapshot": snapshot_id,
        "records": len(records),
        "subsets": {name: subset_stats(rows) for name, rows in subsets.items()},
        "colors": color_stats(records),
        "types": type_stats(records),
        "layouts": counts(Counter(r["layout"] for r in records)),
    }


def subset_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sizes = Counter((r["width"], r["height"]) for r in rows)
    widths = [r["width"] for r in rows]
    heights = [r["height"] for r in rows]
    aspects = [r["width"] / r["height"] for r in rows]
    megapixels = [r["width"] * r["height"] / 1e6 for r in rows]
    shorts = [min(r["width"], r["height"]) for r in rows]
    kept = [min(r["width"], r["height"]) / max(r["width"], r["height"]) for r in rows]
    return {
        "count": len(rows),
        "dimensions": {
            "width": summary(widths),
            "height": summary(heights),
            "aspect_ratio": summary(aspects),
            "megapixels": summary(megapixels),
        },
        "sizes": {f"{w}x{h}": n for (w, h), n in sizes.most_common()},
        "resolution_sweep": [resolution_row(r, shorts) for r in RESOLUTIONS],
        "median_square_crop_kept": round(statistics.median(kept), 4),
        "aspect_ratios": common_aspect_ratios(sizes),
    }


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def percentile(q: float) -> float:
        position = q * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {
        "min": round(ordered[0], 4),
        "p5": round(percentile(0.05), 4),
        "p25": round(percentile(0.25), 4),
        "median": round(statistics.median(ordered), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "p75": round(percentile(0.75), 4),
        "p95": round(percentile(0.95), 4),
        "max": round(ordered[-1], 4),
    }


def resolution_row(resolution: int, shorts: list[int]) -> dict[str, Any]:
    """How many artworks a square center crop to `resolution` can use without much upscaling."""
    total = len(shorts)
    no_upscale = sum(s >= resolution for s in shorts)
    little_upscale = sum(s * UPSCALE_TOLERANCE >= resolution for s in shorts)
    return {
        "resolution": resolution,
        "no_upscale": no_upscale,
        "no_upscale_pct": pct(no_upscale, total),
        "upscale_le_tolerance": little_upscale,
        "upscale_le_tolerance_pct": pct(little_upscale, total),
        "median_upscale": round(resolution / statistics.median(shorts), 3),
    }


def common_aspect_ratios(sizes: Counter[tuple[int, int]]) -> list[dict[str, Any]]:
    """The most common aspect ratios, each distinct (not within the tolerance of a shown one)."""
    total = sum(sizes.values())
    by_ratio: Counter[float] = Counter()
    for (w, h), n in sizes.items():
        by_ratio[round(w / h, 3)] += n

    shown: list[dict[str, Any]] = []
    for ratio, _ in by_ratio.most_common():
        if len(shown) == ASPECT_RATIOS_SHOWN: break
        if any(abs(ratio / s["ratio"] - 1) <= ASPECT_TOLERANCE for s in shown): continue

        near = {
            size: n for size, n in sizes.items()
            if abs(size[0] / size[1] / ratio - 1) <= ASPECT_TOLERANCE
        }
        count = sum(near.values())
        shown.append({
            "ratio": ratio,
            "count": count,
            "share_pct": pct(count, total),
            "long_side_at_least": {
                str(side): sum(n for size, n in near.items() if max(size) >= side)
                for side in LONG_SIDES
            },
        })
    return shown


def color_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    combos: Counter[str] = Counter()
    singles: Counter[str] = Counter()
    for r in records:
        colors = sorted(r["color"], key=COLOR_ORDER.index)
        combos["".join(colors) or "Colorless"] += 1
        for color in colors:
            singles[color] += 1
        if not colors:
            singles["Colorless"] += 1
    return {
        "single": counts(singles),
        "combinations": counts(combos),
        "number_of_colors": counts(Counter(len(r["color"]) for r in records)),
    }


def parse_type_line(type_line: str) -> tuple[set[str], set[str], set[str]]:
    """(card types, supertypes, subtypes) of a type line. Split cards pool both halves."""
    card_types: set[str] = set()
    supertypes: set[str] = set()
    subtypes: set[str] = set()
    for half in type_line.split(" // "):
        main, _, sub = half.partition(" — ")
        for word in main.split():
            (supertypes if word in SUPERTYPES else card_types).add(word)
        for name in MULTI_WORD_SUBTYPES:
            if name in sub:
                subtypes.add(name)
                sub = sub.replace(name, "")
        subtypes.update(sub.split())
    return card_types, supertypes, subtypes


def type_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    card_types: Counter[str] = Counter()
    supertypes: Counter[str] = Counter()
    subtypes: Counter[str] = Counter()
    for r in records:
        c, s, sub = parse_type_line(r["type_line"])
        card_types.update(c)
        supertypes.update(s)
        subtypes.update(sub)
    return {
        "card_types": counts(card_types),
        "supertypes": counts(supertypes),
        "subtypes_total": len(subtypes),
        "top_subtypes": dict(subtypes.most_common(TOP_SUBTYPES)),
    }


def counts(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): n for key, n in counter.most_common()}


def pct(part: int, total: int) -> float:
    return round(100 * part / total, 2) if total else 0.0


# ---------------------------------------------------------------- tables


def print_tables(stats: dict[str, Any]) -> None:
    console.print(f"\n[bold]Snapshot {stats['snapshot']}[/bold]: {stats['records']} artworks")
    print_dimensions(stats)
    print_sizes(stats)
    print_sweep(stats)
    print_aspect_ratios(stats)
    print_counts("Colors (artworks containing the color)", stats["colors"]["single"], stats)
    print_counts("Color combinations", stats["colors"]["combinations"], stats, top=15)
    print_counts("Number of colors", stats["colors"]["number_of_colors"], stats)
    print_counts("Card types (an artwork counts once per type)", stats["types"]["card_types"],
                 stats)
    print_counts("Supertypes", stats["types"]["supertypes"], stats)
    print_counts(
        f"Top {TOP_SUBTYPES} subtypes (of {stats['types']['subtypes_total']})",
        stats["types"]["top_subtypes"], stats,
    )
    print_counts("Layouts", stats["layouts"], stats)


def print_dimensions(stats: dict[str, Any]) -> None:
    table = Table(title="Dimensions")
    table.add_column("metric")
    table.add_column("subset")
    for key in ("min", "p5", "p25", "median", "mean", "p75", "p95", "max"):
        table.add_column(key, justify="right")
    for metric in ("width", "height", "aspect_ratio", "megapixels"):
        for name, label in SUBSETS.items():
            values = stats["subsets"][name]["dimensions"][metric]
            table.add_row(metric, label, *(f"{v:,.2f}" for v in values.values()))
    console.print(table)


def print_sizes(stats: dict[str, Any]) -> None:
    sizes = stats["subsets"]["all"]["sizes"]
    table = Table(title=f"Most common sizes (of {len(sizes)})")
    for column in ("size", "artworks", "%"):
        table.add_column(column, justify="right")
    for size, n in list(sizes.items())[:10]:
        table.add_row(size, f"{n:,}", f"{pct(n, stats['records'])}")
    console.print(table)


def print_sweep(stats: dict[str, Any]) -> None:
    table = Table(title="Resolution sweep: square center crop to R×R")
    table.add_column("R", justify="right")
    for label in SUBSETS.values():
        table.add_column(f"{label}\nno upscale", justify="right")
        table.add_column(f"{label}\n≤{UPSCALE_TOLERANCE}× upscale", justify="right")
        table.add_column(f"{label}\nmedian upscale", justify="right")
    for i, resolution in enumerate(RESOLUTIONS):
        cells = [str(resolution)]
        for name in SUBSETS:
            row = stats["subsets"][name]["resolution_sweep"][i]
            cells += [
                f"{row['no_upscale']:,} ({row['no_upscale_pct']}%)",
                f"{row['upscale_le_tolerance']:,} ({row['upscale_le_tolerance_pct']}%)",
                f"{row['median_upscale']}×",
            ]
        table.add_row(*cells)
    console.print(table)
    for name, label in SUBSETS.items():
        kept = stats["subsets"][name]["median_square_crop_kept"]
        console.print(f"  median share of the image kept by a square crop, {label}: {kept:.0%}")


def print_aspect_ratios(stats: dict[str, Any]) -> None:
    table = Table(title=f"Common aspect ratios (±{ASPECT_TOLERANCE:.0%}), by long side")
    table.add_column("subset")
    table.add_column("ratio", justify="right")
    table.add_column("artworks", justify="right")
    table.add_column("%", justify="right")
    for side in LONG_SIDES:
        table.add_column(f"long ≥ {side}", justify="right")
    for name, label in SUBSETS.items():
        for entry in stats["subsets"][name]["aspect_ratios"]:
            table.add_row(
                label, f"{entry['ratio']:.3f}", f"{entry['count']:,}", f"{entry['share_pct']}",
                *(f"{n:,}" for n in entry["long_side_at_least"].values()),
            )
    console.print(table)


def print_counts(
    title: str, data: dict[str, int], stats: dict[str, Any], top: int | None = None
) -> None:
    table = Table(title=title)
    table.add_column("name")
    table.add_column("artworks", justify="right")
    table.add_column("%", justify="right")
    for name, n in list(data.items())[:top]:
        table.add_row(name, f"{n:,}", f"{pct(n, stats['records'])}")
    console.print(table)


# ---------------------------------------------------------------- figures

# Reference palette (light surface): series 1 blue, series 2 orange.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def save_figures(stats: dict[str, Any], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")  # files only, never a window
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    })
    figures = {
        "sizes.png": figure_sizes,
        "aspect_ratio.png": figure_aspect_ratio,
        "size_scatter.png": figure_size_scatter,
        "resolution_sweep.png": figure_sweep,
        "colors.png": figure_colors,
        "types.png": figure_types,
        "layouts.png": figure_layouts,
    }
    paths = []
    for filename, draw in figures.items():
        fig = draw(stats, plt)
        path = out / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def size_arrays(stats: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """Widths, heights and counts of each exact size, from the stored histogram."""
    widths, heights, ns = [], [], []
    for size, n in stats["subsets"]["all"]["sizes"].items():
        w, h = size.split("x")
        widths.append(int(w))
        heights.append(int(h))
        ns.append(n)
    return widths, heights, ns


def bars(ax: Any, data: dict[str, int], top: int | None = None, log: bool = False) -> None:
    """Horizontal bars, largest on top, each labelled with its count."""
    items = list(data.items())[:top][::-1]
    names, values = [n for n, _ in items], [v for _, v in items]
    ax.barh(names, values, color=BLUE, height=0.7)
    ax.grid(axis="y", visible=False)
    if log: ax.set_xscale("log")
    for y, v in enumerate(values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8, color=INK)
    ax.margins(x=0.15)


def figure_sizes(stats: dict[str, Any], plt: Any) -> Any:
    widths, heights, ns = size_arrays(stats)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, values, label in zip(axes, (widths, heights), ("Width (px)", "Height (px)"),
                                 strict=True):
        ax.hist(values, bins=40, weights=ns, color=BLUE, rwidth=0.9)
        ax.set_xlabel(label)
        ax.set_yscale("log")
    axes[0].set_ylabel("Artworks (log)")
    fig.suptitle(f"Art dimensions, {stats['records']:,} artworks", fontweight="bold")
    return fig


def figure_aspect_ratio(stats: dict[str, Any], plt: Any) -> Any:
    widths, heights, ns = size_arrays(stats)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist([w / h for w, h in zip(widths, heights, strict=True)], bins=80, weights=ns,
            color=BLUE, rwidth=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("Aspect ratio (width ÷ height)")
    ax.set_ylabel("Artworks (log)")
    for entry in stats["subsets"]["all"]["aspect_ratios"]:
        ax.axvline(entry["ratio"], color=ORANGE, linewidth=1.5, linestyle="--")
        ax.text(entry["ratio"], 1.02, f"{entry['ratio']:.2f}", color=INK, fontsize=8,
                ha="center", transform=ax.get_xaxis_transform())
    ax.set_title("Aspect ratio; dashed lines mark the 5 most common", pad=20)
    return fig


def figure_size_scatter(stats: dict[str, Any], plt: Any) -> Any:
    widths, heights, ns = size_arrays(stats)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(widths, heights, s=[12 + 3 * n ** 0.5 for n in ns], color=BLUE, alpha=0.6,
               edgecolors="white", linewidths=0.8)
    for w, h, n in sorted(zip(widths, heights, ns, strict=True), key=lambda t: -t[2])[:3]:
        ax.annotate(f"{w}×{h}  ({n:,})", (w, h), textcoords="offset points", xytext=(8, 8),
                    fontsize=8)
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Exact sizes (marker area grows with the number of artworks)")
    return fig


def figure_sweep(stats: dict[str, Any], plt: Any) -> Any:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, label) in zip(axes, SUBSETS.items(), strict=True):
        rows = stats["subsets"][name]["resolution_sweep"]
        x = [r["resolution"] for r in rows]
        none = [r["no_upscale_pct"] for r in rows]
        little = [r["upscale_le_tolerance_pct"] for r in rows]
        ax.plot(x, none, color=BLUE, linewidth=2, marker="o", markersize=5)
        ax.plot(x, little, color=ORANGE, linewidth=2, marker="o", markersize=5)
        ax.text(x[-1], none[-1], " no upscaling", color=INK, fontsize=8, va="center")
        ax.text(x[-1], little[-1], f" ≤{UPSCALE_TOLERANCE}× upscaling", color=INK, fontsize=8,
                va="center")
        ax.set_xticks(x)
        ax.set_xlim(x[0], x[-1] * 1.15)
        ax.set_ylim(0, 102)
        ax.set_xlabel("Square training resolution R (px)")
        ax.set_title(f"{label}, {stats['subsets'][name]['count']:,}")
    axes[0].set_ylabel("Artworks usable (%)")
    fig.suptitle("Share of artworks whose short side fits a square center crop", fontweight="bold")
    return fig


def figure_colors(stats: dict[str, Any], plt: Any) -> Any:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.4]})
    single = stats["colors"]["single"]
    bars(left, dict(sorted(single.items(), key=lambda kv: -kv[1])))
    left.set_title("Artworks containing each color")
    bars(right, stats["colors"]["combinations"], top=20)
    right.set_title("Color combinations (top 20)")
    return fig


def figure_types(stats: dict[str, Any], plt: Any) -> Any:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [1, 1]})
    bars(left, stats["types"]["card_types"], top=20)
    left.set_title("Card types")
    bars(right, stats["types"]["top_subtypes"])
    right.set_title(f"Top {TOP_SUBTYPES} subtypes")
    return fig


def figure_layouts(stats: dict[str, Any], plt: Any) -> Any:
    fig, ax = plt.subplots(figsize=(8, 7))
    bars(ax, stats["layouts"], log=True)
    ax.set_title("Layouts (log scale)")
    return fig


# ---------------------------------------------------------------- command


def latest_snapshot() -> str:
    """The most recently built local Snapshot (newest manifest), without any network."""
    manifests = list(SNAPSHOT_DIR.glob("*/manifest.jsonl"))
    if not manifests:
        raise SystemExit(f"stats: no snapshot with a manifest.jsonl in {SNAPSHOT_DIR}")
    return max(manifests, key=lambda p: p.stat().st_mtime).parent.name


def read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stats(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Statistics and figures for a Snapshot's manifest.")
    parser.add_argument(
        "--snapshot_id", type=str, default=None,
        help="Snapshot whose manifest.jsonl to load (default: the newest local one).",
    )
    args = parser.parse_args(argv)

    snapshot_id = args.snapshot_id or latest_snapshot()
    manifest = SNAPSHOT_DIR / snapshot_id / "manifest.jsonl"
    if not manifest.is_file():
        raise SystemExit(f"stats: no manifest for snapshot '{snapshot_id}' ({manifest})")

    records = read_manifest(manifest)
    result = compute_stats(records, snapshot_id)

    out = manifest.parent / "stats"
    out.mkdir(exist_ok=True)
    stats_path = out / "stats.json"
    stats_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print_tables(result)
    figures = save_figures(result, out)
    console.print(f"\nstats: wrote {stats_path} and {len(figures)} figures to {out}")
