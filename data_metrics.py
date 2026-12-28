"""
Generate:
1. A four-row ERD/ERS topomap figure for ProtocolI, ProtocolI_only,
   ProtocolII and ProtocolII_only.
2. One average confusion-matrix figure per folder.
3. One permutation-percentile bar chart per folder.

The script automatically loads every matching file in each folder.
"""

import os
import re
import glob
import numpy as np
import mne
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap


# ---------------------------------------------------------------------
# PATHS AND GENERAL SETTINGS
# ---------------------------------------------------------------------
BASE_FOLDER = (
    r"A:\ARTICLES\Frontiers2026orMDPI2026"
    r"\GithubFiles\window_level_5x10_trial_summary"
)

FOLDERS = {
    "ProtocolI": BASE_FOLDER,
    "ProtocolII": BASE_FOLDER,
    "ProtocolI_only": BASE_FOLDER,
    "ProtocolII_only": BASE_FOLDER,
}

DISPLAY_NAMES = {
    "ProtocolI": "Protocol I matched",
    "ProtocolII": "Protocol II matched",
    "ProtocolI_only": "Protocol I independent",
    "ProtocolII_only": "Protocol II independent",
}

PARTICIPANT_START = {
    "ProtocolI": 1,
    "ProtocolII": 1,
    "ProtocolI_only": 7,
    "ProtocolII_only": 14,
}

OUTPUT_FOLDER = BASE_FOLDER
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Font size in the original script was 12 pt.
# Increase all general font sizes by 4 pt.
FONT_SIZE = 20

mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.size"] = FONT_SIZE
mpl.rcParams["axes.titlesize"] = FONT_SIZE
mpl.rcParams["axes.labelsize"] = FONT_SIZE
mpl.rcParams["xtick.labelsize"] = FONT_SIZE
mpl.rcParams["ytick.labelsize"] = FONT_SIZE

# Topomap settings: all participants use the same color limits.
TOPO_VMIN = -1.0
TOPO_VMAX = 1.0

TOPO_CMAP = LinearSegmentedColormap.from_list(
    "brown_white_green",
    ["tab:brown", "white", "tab:green"]
)

# Confusion-matrix colormaps (same logic as in the original script).
GREEN_CMAP = LinearSegmentedColormap.from_list(
    "greens_seq", ["white", "tab:green"]
)
BROWN_CMAP = LinearSegmentedColormap.from_list(
    "browns_seq", ["white", "tab:brown"]
)
ROW_CMAPS = [GREEN_CMAP, BROWN_CMAP]


# ---------------------------------------------------------------------
# ERD/ERS FILE PARSING AND LOADING
# ---------------------------------------------------------------------

def parse_topomap_file(content):
    """Extract ERD/ERS values, sampling frequency and EEG channels."""

    # ---------------------------------------------------------
    # 1. Extract ERD/ERS values
    # ---------------------------------------------------------

    erd_match = re.search(
        r"ERD/ERS\s*:\s*\[([^\]]+)\]",
        content,
        flags=re.IGNORECASE | re.DOTALL
    )

    if not erd_match:
        raise ValueError(
            "Could not find 'ERD/ERS: [...]' in file."
        )

    # Extract numerical values, including scientific notation.
    tokens = re.findall(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|"
        r"[-+]?(?:nan|inf)",
        erd_match.group(1),
        flags=re.IGNORECASE
    )

    erd_ers = np.array(
        [float(x) for x in tokens],
        dtype=float
    )

    # ---------------------------------------------------------
    # 2. Extract sampling frequency
    # ---------------------------------------------------------

    sfreq_match = re.search(
        r"sfreq\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        content,
        flags=re.IGNORECASE
    )

    if not sfreq_match:
        raise ValueError(
            "Could not find sampling frequency ('sfreq')."
        )

    sfreq = float(sfreq_match.group(1))

    # ---------------------------------------------------------
    # 3. Extract EEG channel names
    # ---------------------------------------------------------

    ch_match = re.search(
        r"ch_names\s*:\s*(.+)",
        content,
        flags=re.IGNORECASE
    )

    if not ch_match:
        raise ValueError(
            "Could not find channel names ('ch_names')."
        )

    ch_names = [
        item.strip().strip("'\"[]")
        for item in ch_match.group(1).split(",")
        if item.strip()
    ]

    # ---------------------------------------------------------
    # 4. Validate extracted information
    # ---------------------------------------------------------

    if len(erd_ers) != len(ch_names):
        raise ValueError(
            f"Number of ERD/ERS values ({len(erd_ers)}) "
            f"does not match number of channels ({len(ch_names)})."
        )

    if not np.isfinite(erd_ers).all():
        raise ValueError(
            "ERD/ERS contains non-finite values."
        )

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(
            "Sampling frequency must be a positive finite number."
        )

    return erd_ers, sfreq, ch_names

def load_all_topomaps(base_folder):
    """Load and classify ERD/ERS files from one directory."""

    folder_data = {
        "ProtocolI": [],
        "ProtocolII": [],
        "ProtocolI_only": [],
        "ProtocolII_only": [],
    }

    pattern = re.compile(
        r"^P(\d+)_Protocol(II|I)_erd_ers(?:.*)\.txt$",
        flags=re.IGNORECASE
    )

    files = sorted(glob.glob(os.path.join(base_folder, "*.txt")))

    print(f"\nFound {len(files)} TXT files in: {base_folder}")

    for filepath in files:

        filename = os.path.basename(filepath)
        match = pattern.match(filename)

        if not match:
            continue

        participant_number = int(match.group(1))
        protocol = match.group(2).upper()

        # Assign participant to the appropriate group.
        if protocol == "I" and 1 <= participant_number <= 6:
            group = "ProtocolI"

        elif protocol == "II" and 1 <= participant_number <= 6:
            group = "ProtocolII"

        elif protocol == "I" and 7 <= participant_number <= 13:
            group = "ProtocolI_only"

        elif protocol == "II" and participant_number >= 14:
            group = "ProtocolII_only"

        else:
            print(
                f"[WARNING] File does not fit the participant "
                f"allocation: {filename}"
            )
            continue

        try:
            with open(filepath, "r", encoding="utf-8-sig") as file:
                content = file.read()

            erd_ers, sfreq, ch_names = parse_topomap_file(content)

            info = mne.create_info(
                ch_names=ch_names,
                sfreq=sfreq,
                ch_types="eeg"
            )

            info.set_montage(
                mne.channels.make_standard_montage("standard_1020"),
                on_missing="raise"
            )

            folder_data[group].append({
                "data": erd_ers,
                "info": info,
                "filename": filename,
                "participant_number": participant_number,
            })

            print(f"[OK] {filename} --> {group}")

        except Exception as exc:
            print(f"[WARNING] Could not load {filename}: {exc}")

    # Ensure participants appear in numerical order.
    for group in folder_data:
        folder_data[group].sort(
            key=lambda item: item["participant_number"]
        )

        print(
            f"{group}: loaded {len(folder_data[group])} "
            "topomap file(s)."
        )

    return folder_data


# ---------------------------------------------------------------------
# FOUR-ROW TOPOPLOT FIGURE
# ---------------------------------------------------------------------

def plot_all_topomaps(folder_data, out_path):
    """
    Create one row per folder. The number of columns is determined
    automatically by the folder containing the most topomap files.
    """

    folder_names = list(folder_data.keys())
    max_participants = max(
        (len(folder_data[name]) for name in folder_names),
        default=0
    )

    folder_order = [
        "ProtocolI",
        "ProtocolII",
        "ProtocolI_only",
        "ProtocolII_only",
    ]

    if max_participants == 0:
        print("[WARNING] No topomap files found; topomap figure not created.")
        return

    n_rows = len(folder_names)
    fig, axes = plt.subplots(
        n_rows,
        max_participants,
        figsize=(3.2 * max_participants, 3.5 * n_rows),
        squeeze=False
    )

    # for row, folder_name in enumerate(folder_names):
    for row, folder_name in enumerate(folder_order):
        folder_path = FOLDERS[folder_name]
        participants = folder_data[folder_name]

        for col in range(max_participants):
            ax = axes[row, col]

            participant_number = PARTICIPANT_START[folder_name] + col
            participant_label = f"P{participant_number:02d}"

            if col < len(participants):
                item = participants[col]
                values = item["data"].copy()
                info = item["info"]

                # Keep invalid channels as NaN in the source data.
                # Use zero only in the plotting copy and mark those
                # channels with an X so zero is not mistaken for a
                # measured absence of ERD/ERS.
                invalid = ~np.isfinite(values)
                values_plot = np.nan_to_num(
                    values, nan=0.0, posinf=0.0, neginf=0.0
                )

                mne.viz.plot_topomap(
                    values_plot,
                    info,
                    axes=ax,
                    show=False,
                    contours=0,
                    cmap=TOPO_CMAP,
                    vlim=(TOPO_VMIN, TOPO_VMAX),
                    mask=invalid if invalid.any() else None,
                    mask_params={
                        "marker": "x",
                        "markerfacecolor": "black",
                        "markeredgecolor": "black",
                        "markersize": 8,
                    }
                )

                ax.set_title(participant_label, fontsize=FONT_SIZE + 2)

            else:
                # Hide unused cells if this folder has fewer participants.
                ax.set_visible(False)

            if col == 0:
                ax.text(
                    -0.08, 0.5,
                    DISPLAY_NAMES[folder_name],
                    transform=ax.transAxes,
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=FONT_SIZE,
                    fontweight="bold"
                )

    # Shared colorbar for all four rows.
    fig.subplots_adjust(
        left=0.22,
        right=0.98,
        top=0.95,
        bottom=0.12,
        wspace=0.25,
        hspace=0.45
    )

    cbar_ax = fig.add_axes([0.30, 0.07, 0.40, 0.025])
    norm = mcolors.Normalize(vmin=TOPO_VMIN, vmax=TOPO_VMAX)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=TOPO_CMAP)
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        cax=cbar_ax,
        orientation="horizontal"
    )
    cbar.set_label("Normalized ERD / ERS", fontsize=FONT_SIZE)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=FONT_SIZE - 1)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Topomap figure saved: {out_path}")


# ---------------------------------------------------------------------
# CLASSIFICATION RESULTS: PARSING
# ---------------------------------------------------------------------

def parse_cm_block(text_block):
    """Extract a 2x2 confusion matrix from a text block."""

    match = re.search(
        r"\[\[\s*(\d+)\s+(\d+)\s*\]\s*"
        r"\[\s*(\d+)\s+(\d+)\s*\]\]",
        text_block
    )

    if not match:
        return None

    a, b, c, d = map(int, match.groups())
    return np.array([[a, b], [c, d]])


def parse_metrics_file(filepath):
    """Parse confusion matrices and permutation percentile for one participant."""

    with open(filepath, "r", encoding="utf-8") as file:
        content = file.read()

    rg_marker = "cm (RG + LDA):"
    fbcsp_marker = "cm (FBCSP + LDA):"

    idx_rg = content.find(rg_marker)
    idx_fbcsp = content.find(fbcsp_marker)

    if idx_rg == -1 or idx_fbcsp == -1:
        raise ValueError(
            f"Could not find both confusion-matrix sections in {filepath}"
        )

    rg_block = content[idx_rg:idx_fbcsp]
    fbcsp_block = content[idx_fbcsp:]

    cm_rg = parse_cm_block(rg_block)
    cm_fbcsp = parse_cm_block(fbcsp_block)

    if cm_rg is None or cm_fbcsp is None:
        raise ValueError(f"Could not parse a 2x2 confusion matrix in {filepath}")

    percentile_match = re.search(
        r"Permutation test percentile:\s*([\d.]+)",
        fbcsp_block,
        flags=re.IGNORECASE
    )
    percentile = (
        float(percentile_match.group(1))
        if percentile_match else np.nan
    )

    filename = os.path.splitext(os.path.basename(filepath))[0]
    id_match = re.search(
        r"metrics_FBCSP_RG_(.+?)_cues",
        filename,
        flags=re.IGNORECASE
    )
    participant = id_match.group(1) if id_match else filename

    return {
        "participant": participant,
        "cm_RG": cm_rg,
        "cm_FBCSP": cm_fbcsp,
        "percentile_FBCSP": percentile,
    }


def load_metrics(folder, pattern="metrics_FBCSP_RG_*_cues.txt"):
    """Load every matching classification-results file in a folder."""

    files = sorted(glob.glob(os.path.join(folder, pattern)))

    if not files:
        print(
            f"[WARNING] No classification files matching '{pattern}' "
            f"found in {folder}."
        )
        return []

    results = []
    for filepath in files:
        try:
            results.append(parse_metrics_file(filepath))
        except Exception as exc:
            print(f"[WARNING] Could not parse {filepath}: {exc}")

    print(
        f"{os.path.basename(os.path.normpath(folder))}: "
        f"loaded {len(results)} classification file(s)."
    )
    return results


# ---------------------------------------------------------------------
# AVERAGE CONFUSION MATRICES
# ---------------------------------------------------------------------

def plot_average_confusion_matrices(all_data, out_path):
    """Plot average row-normalized confusion matrices for RG and FBCSP."""

    if not all_data:
        print(f"[WARNING] No classification data; skipping {out_path}")
        return

    cms_rg = np.stack([item["cm_RG"] for item in all_data])
    cms_fbcsp = np.stack([item["cm_FBCSP"] for item in all_data])

    avg_rg = cms_rg.mean(axis=0)
    avg_fbcsp = cms_fbcsp.mean(axis=0)

    def normalize_rows(cm):
        row_sums = cm.sum(axis=1, keepdims=True)
        return np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        ) * 100

    avg_rg_pct = normalize_rows(avg_rg)
    avg_fbcsp_pct = normalize_rows(avg_fbcsp)

    labels = ["Relax-MI", "Walk-MI"]
    norm = mpl.colors.Normalize(vmin=0, vmax=100)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, pct, raw, title in zip(
        axes,
        [avg_rg_pct, avg_fbcsp_pct],
        [avg_rg, avg_fbcsp],
        ["RG + LDA", "FBCSP + LDA"]
    ):
        n_classes = pct.shape[0]

        for i in range(n_classes):
            cmap = ROW_CMAPS[i]

            for j in range(n_classes):
                color = cmap(norm(pct[i, j]))
                y = n_classes - 1 - i

                ax.add_patch(
                    plt.Rectangle(
                        (j, y), 1, 1,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=1.5
                    )
                )

                luminance = (
                    0.299 * color[0]
                    + 0.587 * color[1]
                    + 0.114 * color[2]
                )
                text_color = "white" if luminance < 0.6 else "black"

                ax.text(
                    j + 0.5,
                    y + 0.5,
                    f"{pct[i, j]:.1f}%\n({raw[i, j]:.1f})",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=FONT_SIZE
                )

        ax.set_xlim(0, n_classes)
        ax.set_ylim(0, n_classes)
        ax.set_xticks(np.arange(n_classes) + 0.5)
        ax.set_yticks(np.arange(n_classes) + 0.5)
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels[::-1])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=FONT_SIZE + 2)
        ax.set_aspect("equal")

        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.tight_layout(rect=[0, 0, 0.88, 1])

    cbar_ax_green = fig.add_axes([0.91, 0.55, 0.018, 0.32])
    cbar_ax_brown = fig.add_axes([0.91, 0.13, 0.018, 0.32])

    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=GREEN_CMAP),
        cax=cbar_ax_green,
        label="Relax-MI (%)"
    )
    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=BROWN_CMAP),
        cax=cbar_ax_brown,
        label="Walk-MI (%)"
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Confusion-matrix figure saved: {out_path}")


# ---------------------------------------------------------------------
# PERMUTATION PERCENTILE BAR CHARTS
# ---------------------------------------------------------------------
def plot_percentiles(all_data, out_path, folder_name, threshold=95):
    """Plot one permutation-test percentile bar per participant."""

    if not all_data:
        print(f"[WARNING] No classification data; skipping {out_path}")
        return

    participants = [
        f"P{PARTICIPANT_START[folder_name] + i:02d}"
        for i in range(len(all_data))
    ]

    # Print original participant name and assigned label
    print(f"\n{DISPLAY_NAMES[folder_name]}")
    for item, assigned_label in zip(all_data, participants):
        print(
            f"Original name: {item['participant']} "
            f"--> Assigned label: {assigned_label}"
        )
    percentiles = np.array(
        [item["percentile_FBCSP"] for item in all_data],
        dtype=float
    )

    colors = [
        "tab:green" if np.isfinite(p) and p >= threshold else "tab:brown"
        for p in percentiles
    ]

    fig_width = max(8, 0.65 * len(participants))
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))

    x_positions = np.arange(len(participants))
    plot_values = np.nan_to_num(percentiles, nan=0.0)

    bars = ax.bar(
        x_positions,
        plot_values,
        color=colors,
        width=0.60
    )

    
    for bar, percentile in zip(bars, percentiles):
        if np.isfinite(percentile):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                percentile + 1.5,
                f"{percentile:.1f}",
                ha="center",
                va="bottom",
                fontsize=FONT_SIZE - 1
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                2,
                "N/A",
                ha="center",
                va="bottom",
                fontsize=FONT_SIZE - 1
            )

    ax.axhline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.2
    )

    ax.text(
        max(len(participants) - 0.4, 0),
        threshold + 1.5,
        f"{threshold}% threshold",
        fontsize=FONT_SIZE - 1,
        ha="right"
    )

    ax.set_ylim(0, 112)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(participants, rotation=45, ha="right")
    ax.set_ylabel("Percentile (permutation test)")
    ax.set_xlabel("Participant")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Percentile bar chart saved: {out_path}")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":

    # Load and classify all ERD/ERS files from the main directory.
    topomap_data = load_all_topomaps(BASE_FOLDER)

    # Create the combined four-row topomap figure.
    topomap_out = os.path.join(
        OUTPUT_FOLDER,
        "topoplots_all_four_protocols.png"
    )

    plot_all_topomaps(topomap_data, topomap_out)

    print("\nTopomap processing finished.")