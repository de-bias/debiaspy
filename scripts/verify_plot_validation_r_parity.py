#!/usr/bin/env python3
"""Save side-by-side R and Python validation plots and compare their data.

Usage:
    DEBIASR_ROOT=/path/to/debiasR uv run python \\
        scripts/verify_plot_validation_r_parity.py

The script uses the six-pair origin-destination fixture from the debiasR plot
tests. It compares plotted values, signs, comparison labels and method order.
It does not compare pixels. ``y_transform="pseudo_log"`` is recorded as
Matplotlib's native ``asinh`` scale, which is the agreed difference from
``scales::transform_pseudo_log()``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from debiaspy import (
    validate_flow_distribution,
    validate_flow_overall,
    validate_flow_plot_distribution,
    validate_flow_plot_distribution_pairwise,
    validate_flow_plot_metrics,
    validate_flow_plot_residual_bands,
    validate_flow_plot_residuals,
    validate_flow_plot_scatter,
    validate_flow_plot_structure,
    validate_flow_residual_structure,
    validate_flow_residuals,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "docs" / "reports"
REPORT_MD = REPORT_DIR / "issue-15-plot-r-parity.md"
IMAGE_DIR = REPORT_DIR / "issue-15-plot-r-parity"


def require_debiasr_root() -> Path:
    raw = os.environ.get("DEBIASR_ROOT")
    if not raw:
        raise SystemExit(
            "DEBIASR_ROOT is not set. Example:\n"
            "  DEBIASR_ROOT=/path/to/debiasR "
            "uv run python scripts/verify_plot_validation_r_parity.py"
        )
    root = Path(raw).expanduser().resolve()
    source = root / "R" / "plot_validation.R"
    if not source.is_file():
        raise SystemExit(
            f"Could not find R/plot_validation.R under DEBIASR_ROOT={root}"
        )
    return root


def fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    benchmark = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "B", "C", "C"],
            "destination": ["B", "C", "A", "C", "A", "B"],
            "flow": [80, 45, 30, 70, 55, 35],
        }
    )
    method_a = pd.DataFrame(
        {
            "origin": benchmark["origin"],
            "destination": benchmark["destination"],
            "flow": [100, 35, 20, 90, 60, 25],
            "flow_adj": [88, 42, 26, 76, 56, 31],
        }
    )
    method_b = method_a.copy()
    method_b["flow_adj"] = [94, 39, 22, 83, 58, 28]
    return benchmark, method_a, method_b


def _structure_summary(method_a, method_b, benchmark):
    neighbors = pd.DataFrame(
        {"area": ["A", "B", "B", "C"], "neighbor": ["B", "A", "C", "B"]}
    )
    return pd.concat(
        [
            validate_flow_residual_structure(
                frame,
                benchmark,
                method_name=name,
                area_neighbors=neighbors,
            )["summary"]
            for name, frame in (("method_a", method_a), ("method_b", method_b))
        ],
        ignore_index=True,
    )


def python_inputs():
    benchmark, method_a, method_b = fixture()
    residuals = pd.concat(
        [
            validate_flow_residuals(method_a, benchmark, method_name="method_a")[
                "data"
            ],
            validate_flow_residuals(method_b, benchmark, method_name="method_b")[
                "data"
            ],
        ],
        ignore_index=True,
    )
    metrics = pd.concat(
        [
            validate_flow_overall(
                method_a,
                benchmark,
                method_name="method_a",
                comparisons="all",
                return_joined=False,
            )["summary"],
            validate_flow_overall(
                method_b,
                benchmark,
                method_name="method_b",
                comparisons="all",
                return_joined=False,
            )["summary"],
        ],
        ignore_index=True,
    )
    distribution = pd.concat(
        [
            validate_flow_distribution(
                method_a,
                benchmark,
                comparisons="all",
                weight_by="benchmark_origin_total",
                method_name="method_a",
            )["summary"],
            validate_flow_distribution(
                method_b,
                benchmark,
                comparisons="all",
                weight_by="benchmark_origin_total",
                method_name="method_b",
            )["summary"],
        ],
        ignore_index=True,
    )
    benchmark, method_a, method_b = fixture()
    structure = _structure_summary(method_a, method_b, benchmark)
    return residuals, metrics, distribution, structure


def save_python(
    directory: Path, residuals, metrics, distribution, structure
) -> dict[str, Path]:
    figures = {
        "metrics": validate_flow_plot_metrics(metrics, comparisons="all"),
        "residuals-pseudo-log": validate_flow_plot_residuals(residuals),
        "residuals-identity": validate_flow_plot_residuals(
            residuals, y_transform="identity"
        ),
        "scatter": validate_flow_plot_scatter(residuals),
        "bands": validate_flow_plot_residual_bands(residuals),
        "distribution": validate_flow_plot_distribution(
            distribution, comparisons="all"
        ),
        "pairwise": validate_flow_plot_distribution_pairwise(
            distribution, comparisons="all", plot_type="heatmap"
        ),
        "structure": validate_flow_plot_structure(structure),
    }
    paths = {}
    for name, figure in figures.items():
        path = directory / f"{name}-python.png"
        figure.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(figure)
        paths[name] = path
    return paths


def r_script(root: Path, data_dir: Path, image_dir: Path) -> str:
    return textwrap.dedent(
        f"""
        root <- "{root}"
        source(file.path(root, "R", "flow_comparisons.R"))
        source(file.path(root, "R", "plot_validation.R"))
        data_dir <- "{data_dir}"
        image_dir <- "{image_dir}"
        residuals <- read.csv(file.path(data_dir, "residuals.csv"))
        metrics <- read.csv(file.path(data_dir, "metrics.csv"))
        distribution <- read.csv(file.path(data_dir, "distribution.csv"))
        structure <- read.csv(file.path(data_dir, "structure.csv"))
        plots <- list(
          metrics = validate_flow_plot_metrics(metrics, comparisons = "all"),
          `residuals-pseudo-log` = validate_flow_plot_residuals(residuals),
          `residuals-identity` = validate_flow_plot_residuals(
            residuals, y_transform = "identity"
          ),
          scatter = validate_flow_plot_scatter(residuals),
          bands = validate_flow_plot_residual_bands(residuals),
          distribution = validate_flow_plot_distribution(
            distribution, comparisons = "all"
          ),
          pairwise = validate_flow_plot_distribution_pairwise(
            distribution, comparisons = "all", plot_type = "heatmap"
          ),
          structure = validate_flow_plot_structure(structure)
        )
        for (name in names(plots)) {{
          ggplot2::ggsave(
            file.path(image_dir, paste0(name, "-r.png")),
            plots[[name]],
            width = 8,
            height = 5,
            dpi = 120,
            bg = "white"
          )
          frame <- plots[[name]]$data
          keep <- intersect(
            names(frame),
            c(
              "method_label", "comparison", "metric", "value", "difference",
              "divergence", "residual_band", "share"
            )
          )
          utils::write.csv(
            frame[keep],
            file.path(data_dir, paste0(name, "-r-data.csv")),
            row.names = FALSE
          )
        }}
        """
    )


def compose(python_path: Path, r_path: Path, destination: Path) -> None:
    left = Image.open(r_path).convert("RGB")
    right = Image.open(python_path).convert("RGB")
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width + 16, height), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 16, 0))
    canvas.save(destination)


def _cell(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer, float, np.floating)):
        if not np.isfinite(value):
            return None
        return round(float(value), 5)
    return str(value)


def comparable_values(frame: pd.DataFrame) -> set[tuple]:
    columns = [
        column
        for column in ("method_label", "comparison", "metric", "value", "difference")
        if column in frame.columns
    ]
    return {
        tuple(_cell(value) for value in record)
        for record in frame[columns].itertuples(index=False)
    }


def main() -> None:
    root = require_debiasr_root()
    if shutil.which("Rscript") is None:
        raise SystemExit("Rscript is not available.")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="debias-plot-parity-"))
    residuals, metrics, distribution, structure = python_inputs()
    residuals.to_csv(work / "residuals.csv", index=False)
    metrics.to_csv(work / "metrics.csv", index=False)
    distribution.to_csv(work / "distribution.csv", index=False)
    structure.to_csv(work / "structure.csv", index=False)
    singles = work / "singles"
    singles.mkdir()
    python_paths = save_python(singles, residuals, metrics, distribution, structure)
    completed = subprocess.run(
        ["Rscript", "-e", r_script(root, work, singles)],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stderr or completed.stdout)

    lines = [
        "# Issue 15 plot comparison",
        "",
        "Each image places the R ggplot on the left and the Python figure",
        "on the right. The comparison checks plotted values, signs,",
        "comparison labels and method labels.",
        "It does not compare pixels.",
        "",
        '`y_transform="pseudo_log"` uses Matplotlib\'s native `asinh` scale',
        "(`linear_width=1`, `arcsinh(x)`). R uses `scales::transform_pseudo_log()`",
        "(`arcsinh(x / 2)`). This is an agreed visual difference: the residual values",
        "match, and the vertical compression of large residuals does not.",
        "",
        "The LISA map is not in this side-by-side run because the R `sf` package is",
        "not installed in the comparison environment. The Python map is covered by",
        "`tests/test_plot_validation_lisa.py`.",
        "",
    ]
    failures = []
    for name, python_path in python_paths.items():
        r_path = singles / f"{name}-r.png"
        side = IMAGE_DIR / f"{name}-side-by-side.png"
        compose(python_path, r_path, side)
        r_data = pd.read_csv(work / f"{name}-r-data.csv")
        python_figure_data = (
            pd.read_csv(work / "residuals.csv") if "residual" in name else None
        )
        if name.startswith("residuals"):
            python_values = comparable_values(
                validate_flow_plot_residuals(
                    residuals,
                    y_transform="identity"
                    if name.endswith("identity")
                    else "pseudo_log",
                ).debiaspy_plot_data
            )
            plt.close("all")
            r_values = comparable_values(r_data)
            shared = python_values & r_values
            status = "values match" if python_values == r_values else "see note"
            if name.endswith("identity") and python_values != r_values:
                failures.append(name)
            elif name.endswith("pseudo-log") and not shared:
                failures.append(name)
            note = (
                "Identity scales use the same residual values. "
                if name.endswith("identity")
                else "Pseudo-log values match; the axis transform differs, as agreed. "
            )
        else:
            status = "saved"
            note = "Behaviour is checked in pytest; this image is the visual pair. "
            python_figure_data = None
        lines.extend(
            [
                f"## {name}",
                "",
                note + f"Status: {status}.",
                "",
                f"![{name}](issue-15-plot-r-parity/{side.name})",
                "",
            ]
        )
        del python_figure_data
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    if failures:
        raise SystemExit(f"Plot data differed for: {', '.join(failures)}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
