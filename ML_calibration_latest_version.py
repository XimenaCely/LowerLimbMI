# Python 3.11
##############################################################Libraries##########################################################################
import csv
import sys
import os
import re
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
import numpy as np
import pyxdf
import mne
print(mne.__version__)
import logging
logger = logging.getLogger(__name__)
# from misc.xdf2mne import stream2raw
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams["toolbar"] = "None"
mne.set_log_level(verbose="WARNING")
from pyriemann.utils.mean import mean_covariance
from pyriemann.utils.tangentspace import tangent_space
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mne.decoding import CSP
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from pathlib import Path
from collections import Counter
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from matplotlib.colors import ListedColormap
from copy import deepcopy
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

classMI= 'WALK'
classrest= 'RELAX'
marker_out = 2
INPUT_FOLDER = Path(r"A:\ARTICLES\Frontiers2026orMDPI2026\GithubFiles")
MATCHED_PARTICIPANTS = [f"P{i:02d}" for i in range(1, 7)]
INDEPENDENT_PARTICIPANTS = ([f"P{i:02d}" for i in range(7, 14)] + [f"P{i:02d}" for i in range(14, 21)])
RELAX_LENGTH_SECONDS = 10.0

CAP_LABELS = ("Fp1 Fz F3 F7 F9 FC5 FC1 C3 T7 CP5 CP1 Pz P3 P7 P9 O1 Oz O2 P10 P8 P4 CP2 CP6 T8 C4 Cz FC2 FC6 F10 F8 F4 Fp2").split()
ALTERNATE_LABELS = ("Fp1 Fz F3 F7 FT9 FC5 FC1 C3 T7 TP9 CP5 CP1 Pz P3 P7 O1 Oz O2 P4 P8 TP10 CP6 CP2 Cz C4 T8 FT10 FC6 FC2 F4 F8 Fp2").split()

INCLUDE_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8','FC5', 'FC1', 'FC2', 'FC6','C3', 'Cz', 'C4','CP5', 'CP1', 'CP2', 'CP6','P7', 'P3', 'Pz', 'P4', 'P8']
TARGET_LAPLACE = ['Fz', 'C3', 'C4', 'Pz', 'F3', 'F4', 'P3', 'P4']
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30)]
WINDOW_SECONDS = 2.0
WINDOW_OVERLAP = 0.40
ERD_ERS = False
INSPECT_ICA = False
BAD_EEG_BY_RECORDING = {}
N_PERMUTATIONS = 100  # Initial test. Increase for the full analysis.

# EXACT column names required by your statistical analysis
REQUIRED_COLUMNS = [
    "Participant",
    "Accuracy_RG",
    "Kappa_RG",
    "Precision_RG",
    "Recall_RG",
    "Specificity_RG",
    "P_value_RG",
    "Accuracy_FBCSP",
    "Kappa_FBCSP",
    "Precision_FBCSP",
    "Recall_FBCSP",
    "Specificity_FBCSP",
    "P_value_FBCSP",
    "Percentile_FBCSP",
    "Best_CSP_components",
]

# Additional useful metrics
EXTRA_COLUMNS = [
    "Balanced_Accuracy_RG",
    "Dev_CV_Mean_Balanced_Accuracy_RG",
    "Dev_CV_Repeat_SD_Balanced_Accuracy_RG",
    "Balanced_Accuracy_FBCSP",
    "Dev_CV_Mean_Balanced_Accuracy_FBCSP",
    "Dev_CV_Repeat_SD_Balanced_Accuracy_FBCSP",
    "N_Heldout_Trials",
    "N_Test_Windows",
    "TN_RG", "FP_RG", "FN_RG", "TP_RG",
    "TN_FBCSP", "FP_FBCSP",
    "FN_FBCSP", "TP_FBCSP",
    "Best_RG_parameters_all_folds",
    "Best_CSP_components_all_folds",
    "Best_RG_shrinkage",
    "N_Permutations_Completed",
]

#####################################################################Functions##########################################################################
def apply_cap_labels(stream):
    info = stream["info"]
    channels = info["desc"][0]["channels"][0]["channel"]
    saved_labels = [ch["label"][0] for ch in channels]
    data = np.asarray(stream["time_series"])

    if data.ndim != 2 or data.shape[1] != len(saved_labels):
        raise ValueError(
            f"{info['name'][0]}: data shape {data.shape} does not match "
            f"the {len(saved_labels)} channel labels"
        )

    # Select EEG columns in their original amplifier order.
    accelerometer_labels = {"ACC_X", "ACC_Y", "ACC_Z"}
    eeg_indices = [
        i for i, label in enumerate(saved_labels)
        if label not in accelerometer_labels
    ]
    eeg_labels = [saved_labels[i] for i in eeg_indices]

    if eeg_labels != CAP_LABELS and eeg_labels != ALTERNATE_LABELS:
        raise ValueError(
            f"{info['name'][0]}: unrecognized EEG layout after removing "
            f"accelerometer channels: {eeg_labels}"
        )

    # Files already using the configured EEG layout need no changes.
    if len(eeg_indices) == len(saved_labels) and eeg_labels == CAP_LABELS:
        return stream

    corrected = stream.copy()
    corrected["info"] = deepcopy(info)

    if len(eeg_indices) != len(saved_labels):
        corrected["time_series"] = data[:, eeg_indices]

    # Keep the metadata aligned with the selected data columns.
    channel_info = corrected["info"]["desc"][0]["channels"][0]
    selected_channels = [channel_info["channel"][i] for i in eeg_indices]

    # Preserve your existing positional mapping from ALTERNATE_LABELS to CAP_LABELS.
    for channel, cap_label in zip(selected_channels, CAP_LABELS):
        channel["label"] = [cap_label]

    channel_info["channel"] = selected_channels
    corrected["info"]["channel_count"] = [str(len(selected_channels))]

    logger.info(
        "%s | input columns=%d | EEG columns=%d | removed=%s",
        info["name"][0],
        len(saved_labels),
        len(eeg_indices),
        [name for name in saved_labels if name in accelerometer_labels],
    )
    return corrected

def ch_type_transform_default(t):
    valid_types = [
        'mag', 'grad', 'eeg', 'eog', 'ecg', 'emg',
        'stim', 'misc', 'resp', 'bio', 'chpi',
        'exci', 'ias', 'syst', 'seeg', 'dbs',
        'fnirs_cw_amplitude', 'fnirs_fd_ac_amplitude',
        'fnirs_fd_phase', 'fnirs_od', 'hbo', 'hbr',
        'csd', 'temperature', 'gsr'
    ]

    return t if t in valid_types else 'misc'

def stream2raw(stream, marker_stream=None, marker_out=0,
               ch_type_transform=ch_type_transform_default):
    """
    Transform an XDF data stream into an MNE RawArray object.
    Optionally, add annotations from a marker stream.

    Parameters
    ----------
    stream : dict
        XDF data stream.
    marker_stream : dict, optional
        XDF marker stream.
    marker_out : int, optional
        Marker channel to use.
    ch_type_transform : function, optional
        Function to transform XDF channel types into MNE channel types.

    Returns
    -------
    raw : mne.io.RawArray
        MNE raw object containing the signal and optional annotations.
    """

    # Extract stream information
    t_original = stream['time_stamps']
    sfreq = float(stream['info']['effective_srate'])
    stream_type = ch_type_transform(stream['info']['type'][0])
    data = stream['time_series'].T
    channel_count = int(stream['info']['channel_count'][0])
    desc = stream['info']['desc'][0]
    ch_names = []
    ch_types = []
    if 'channels' in desc:
        for channel in desc['channels'][0]['channel']:
            ch_names.append(channel['label'][0])
            if 'type' in channel:
                ch_types.append(ch_type_transform(channel['type'][0]))
            else:
                ch_types.append(stream_type)
    if len(ch_names) != channel_count:
        logger.warning(f"Description is missing {channel_count - len(ch_names)} channel names. Resorting to enumeration")
        ch_names = channel_count
    elif len(ch_names) != len(ch_types):
        logger.warning(
            "Channel types not consistently given. "
            "Resorting to stream channel type"
        )
        ch_types = stream_type

    # Create MNE RawArray
    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = mne.io.RawArray(data=data, info=info)

    raw.set_channel_types({
        ch_name: 'eeg'
        for ch_name in raw.ch_names
    })

    # Add marker annotations, if a marker stream is provided
    if marker_stream is not None:
        markers = np.array(marker_stream['time_series'])[:, marker_out]
        markers_t = marker_stream['time_stamps']

        onsets = markers_t - t_original[0]

        annotations = mne.Annotations(
            onset=onsets,
            duration=[0] * len(onsets),
            description=markers
        )

        raw.set_annotations(annotations)

    return raw

def sliding_window_epochs(epochs, window, step, *, edge_samples):
    """Extract complete windows inside the usable part of each trial."""
    data = epochs.get_data(copy=False)
    n_times = data.shape[-1]

    if window < 2 or step < 1 or edge_samples < 0:
        raise ValueError(
            f"Invalid window settings: window={window}, "
            f"step={step}, edge_samples={edge_samples}"
        )

    first_start = edge_samples
    last_start = n_times - edge_samples - window

    if last_start < first_start:
        raise ValueError(
            f"Trial has {n_times} samples. A {window}-sample window "
            f"with {edge_samples} edge samples excluded on each side "
            f"requires at least {window + 2 * edge_samples} samples."
        )

    windows = []
    trial_ids = []
    for trial_idx, trial in enumerate(data):
        for start in range(first_start, last_start + 1, step):
            windows.append(trial[:, start:start + window])
            trial_ids.append(trial_idx)

    window_epochs = mne.EpochsArray(
        np.stack(windows),
        epochs.info.copy(),
        tmin=0,
        verbose=False,
    )
    return window_epochs, np.asarray(trial_ids, dtype=int)

def compute_covariances(X, shrinkage=0.1):
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError("Expected X: (n_windows, n_channels, n_samples)")
    if not 0 < shrinkage <= 1:
        raise ValueError("shrinkage must be in (0, 1]")
    if X.shape[-1] < 2:
        raise ValueError("At least 2 samples required")
    n_windows, n_channels, _ = X.shape
    covariances = np.empty((n_windows, n_channels, n_channels))
    identity = np.eye(n_channels)
    for i, epoch in enumerate(X):
        C = np.cov(epoch)
        target_scale = np.trace(C) / n_channels
        if not np.isfinite(target_scale) or target_scale <= 0:
            raise ValueError(f"Degenerate covariance at window {i}")
        C_shrunk = ((1 - shrinkage) * C + shrinkage * target_scale * identity)
        # Remove numerical asymmetry.
        covariances[i] = 0.5 * (C_shrunk + C_shrunk.T)
    return covariances

def riemann(array, reference=None, cov_shrinkage=0.1):
    covariances = compute_covariances(array, shrinkage=cov_shrinkage,)
    if reference is None:
        reference = mean_covariance(covariances)
    features = tangent_space(covariances, reference)
    return features, reference

def inspect_candidate_windows(raw_windows, candidate_indices, trial_ids, y_windows, ch_names, sfreq):
    raw_windows = np.asarray(raw_windows)
    for idx in candidate_indices:
        data = raw_windows[idx] * 1e6  # Convert V to microvolts
        n_channels, n_samples = data.shape
        time = np.arange(n_samples) / sfreq
        # Vertical offsets for displaying channels
        scale = np.median(np.std(data, axis=1))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        offset = np.arange(n_channels) * 5 * scale
        fig, ax = plt.subplots(figsize=(12, 7))
        for ch in range(n_channels):
            ax.plot(time, data[ch] + offset[ch], linewidth=0.8)
        ax.set_yticks(offset)
        ax.set_yticklabels(ch_names)
        trial_id = trial_ids[idx]
        class_id = y_windows[idx]
        class_name = ("Relax" if class_id == 0 else "Walk MI")
        ax.set_title(f"Candidate window {idx} | " f"Trial {trial_id} | {class_name}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("EEG channels (µV, vertically offset)")
        ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.show(block=True)
        plt.close(fig)

def detect_outliers(X_feat, y, contamination=0.05, random_state=42):
    X_feat = np.asarray(X_feat, dtype=float)
    y = np.asarray(y)
    if X_feat.ndim != 2 or len(y) != len(X_feat):
        raise ValueError("Invalid feature or label dimensions.")
    if not np.isfinite(X_feat).all():
        raise ValueError("Features contain NaN or infinite values.")
    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")
    outlier_mask = np.zeros(len(y), dtype=bool)
    for class_id in np.unique(y):
        class_indices = np.flatnonzero(y == class_id)
        X_class = X_feat[class_indices]
        if len(class_indices) < 5:
            raise ValueError(f"Too few windows in class {class_id}.")
        # Robust scaling for outlier detection
        scaler = RobustScaler()
        X_class_scaled = scaler.fit_transform(X_class)
        detector = IsolationForest( n_estimators=300, contamination=contamination, random_state=random_state)
        predictions = detector.fit_predict(X_class_scaled)
        # -1 = candidate outlier
        outlier_mask[class_indices] = predictions == -1
    return np.flatnonzero(outlier_mask)

def ask_confirmed_artifacts(candidate_indices):
    candidate_indices = np.unique(np.asarray(candidate_indices, dtype=int))
    if len(candidate_indices) == 0:
        print("\nNo candidate outliers detected.")
        return np.array([], dtype=int)
    print("\n" + "=" * 60)
    print("MANUAL EEG ARTIFACT CONFIRMATION")
    print("=" * 60)
    print("Candidate window indices:")
    print(candidate_indices.tolist())
    print("\nEnter the indices of confirmed artifacts, separated by commas.")
    print("Press ENTER to keep all windows.")
    while True:
        user_input = input("\nConfirmed artifact indices: ").strip()
        if user_input == "":
            return np.array([], dtype=int)
        try:
            selected = np.array([int(i.strip()) for i in user_input.split(",")], dtype=int)
        except ValueError:
            print("Invalid input. Enter integers separated by commas.")
            continue
        selected = np.unique(selected)
        invalid = np.setdiff1d(selected, candidate_indices)
        if len(invalid) > 0:
            print(f"These indices were not detected as candidates: " f"{invalid.tolist()}")
            print("Please select from the displayed candidates.")
            continue
        return selected
    
# Exploratory PCA visualization of the full dataset (not cross-validated).
def plot_pca(X_feat, y, output_path, base_name, plot_type="RG", outlier_mode="none", confirmed_artifact_indices=None, contamination=0.05, show=True):
    X_feat = np.asarray(X_feat, dtype=float)
    y = np.asarray(y)
    if X_feat.ndim != 2:
        raise ValueError("X_feat must be 2D.")
    if len(y) != len(X_feat):
        raise ValueError("Features and labels do not match.")
    if X_feat.shape[0] < 3 or X_feat.shape[1] < 2:
        raise ValueError("Insufficient data for 2D PCA.")
    if not np.isfinite(X_feat).all():
        raise ValueError("Features contain NaN or infinite values.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected labels 0 (Relax) and 1 (Walk MI).")
    if outlier_mode not in ["none", "manual", "auto"]:
        raise ValueError("Invalid outlier_mode.")
    if outlier_mode == "none":
        excluded_indices = np.array([], dtype=int)
    elif outlier_mode == "manual":
        if confirmed_artifact_indices is None:
            excluded_indices = np.array([], dtype=int)
        else:
            raw_indices = np.asarray(confirmed_artifact_indices)
            if raw_indices.size == 0:
                excluded_indices = np.array([], dtype=int)
            else:
                if not np.issubdtype(raw_indices.dtype, np.integer):
                    raise ValueError("Artifact indices must be integers.")
                excluded_indices = np.unique(raw_indices.astype(int))
        if np.any(excluded_indices < 0) or np.any(excluded_indices >= len(X_feat)):
            raise ValueError("Invalid artifact window index.")
    elif outlier_mode == "auto":
        excluded_indices = detect_outliers(X_feat=X_feat, y=y, contamination=contamination)
    valid_mask = np.ones(len(y), dtype=bool)
    valid_mask[excluded_indices] = False
    X_valid = X_feat[valid_mask]
    y_valid = y[valid_mask]
    if X_valid.shape[0] < 3:
        raise ValueError("Too few windows remaining.")
    class_counts = np.bincount(y_valid.astype(int), minlength=2)
    if np.min(class_counts) < 2:
        raise ValueError("Insufficient observations in one class.")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_valid)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    explained_variance = (pca.explained_variance_ratio_ * 100)
    total_variance = explained_variance.sum()
    lda_vis = LinearDiscriminantAnalysis()
    lda_vis.fit(X_pca, y_valid)
    # Dynamic plotting limits
    x_min, x_max = X_pca[:, 0].min(), X_pca[:, 0].max()
    y_min, y_max = X_pca[:, 1].min(), X_pca[:, 1].max()
    x_padding = max((x_max - x_min) * 0.07, 0.5)
    y_padding = max((y_max - y_min) * 0.07, 0.5)
    x_min -= x_padding
    x_max += x_padding
    y_min -= y_padding
    y_max += y_padding
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    # LDA predicted regions
    Z = lda_vis.predict(grid).reshape(xx.shape)
    # LDA decision scores
    decision_scores = lda_vis.decision_function(grid).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    # Soft background colors matching the classes
    region_colors = ListedColormap([
        "#d9ead9",  # Relax
        "#eadbd7"   # Walk MI
    ])
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], cmap=region_colors, alpha=0.45)
    # Explicit LDA decision boundary
    if (np.min(decision_scores) <= 0 and np.max(decision_scores) >= 0):
        ax.contour(xx, yy, decision_scores, levels=[0], colors="black", linewidths=2.2, linestyles="--")
        # Legend entry for the decision boundary
        ax.plot([], [], color="black", linewidth=2.2, linestyle="--", label="LDA decision boundary")
    colors = {0: "tab:green", 1: "tab:brown"}
    class_names = { 0: "Relax", 1: "Walk MI"}
    for class_id in [0, 1]:
        mask = y_valid == class_id
        ax.scatter( X_pca[mask, 0], X_pca[mask, 1],  color=colors[class_id],  label=(f"{class_names[class_id]} " f"(n={mask.sum()})"), alpha=0.65, s=40, edgecolors="black", linewidths=0.3, zorder=3)
    ax.set_xlabel(f"PC1 ({explained_variance[0]:.1f}%)", fontsize=14)
    ax.set_ylabel(f"PC2 ({explained_variance[1]:.1f}%)",  fontsize=14)
    ax.set_title(f"{plot_type} - Window-level PCA\n" f"Explained variance: {total_variance:.1f}%", fontsize=15)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.2)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    plt.tight_layout()
    os.makedirs(output_path, exist_ok=True)
    filename = f"PCA_{plot_type}_{base_name}.png"
    full_output_path = os.path.join(output_path, filename)
    fig.savefig(full_output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"\n{plot_type} PCA")
    print(f"Outlier mode: {outlier_mode}")
    print(f"Original windows: {len(y)}")
    print(f"Excluded windows: {len(excluded_indices)}")
    print(f"Retained windows: {len(y_valid)}")
    print(f"PC1: {explained_variance[0]:.2f}%")
    print(f"PC2: {explained_variance[1]:.2f}%")
    print(f"Total variance: {total_variance:.2f}%")
    print(f"Saved: {full_output_path}")
    return (scaler, pca, X_pca, excluded_indices, valid_mask)

def load_xdf_streams(filepath, protocol):
    # logger.info(f"Loading XDF: {filepath}")
    # Main EEG streams
    main_streams, fileheader = pyxdf.load_xdf(str(filepath),dejitter_timestamps=True, select_streams=[{'name': 'SourceEEG'},{'name': 'SourceData'},{'name': 'LiveAmpSN-054211-0207'},{'name': 'LiveAmpSN-054208-0183'}])
    for i, candidate in enumerate(main_streams):
        info = candidate["info"]
        logger.info(
            "%s | candidate[%d] | name=%s | data shape=%s | declared channels=%s",
            Path(filepath).name,
            i,
            info["name"][0],
            np.shape(candidate["time_series"]),
            info.get("channel_count"),
        )
    stream = apply_cap_labels(main_streams[0])
    stream["time_series"] = stream["time_series"] / 1_000_000
    # Marker stream
    marker_stream, _ = pyxdf.load_xdf(str(filepath), dejitter_timestamps=True, select_streams=[{'name': 'TaskOutput'}])
    # Preprocessed stream
    preprocessed_stream, _ = pyxdf.load_xdf(str(filepath),dejitter_timestamps=True, select_streams=[{'name': 'PreprocessedData'}])
    streams = {"main": stream,  "marker": marker_stream[0], "preprocessed": preprocessed_stream[0]}
    # LaplaceData only exists in Protocol I
    if protocol == "ProtocolI":
        laplace_stream, _ = pyxdf.load_xdf(str(filepath), dejitter_timestamps=True, select_streams=[{'name': 'LaplaceData'}])
        streams["laplace"] = laplace_stream[0]
    return streams, fileheader

def load_optional_laplace(filepath):
    try:
        laplace_streams, _ = pyxdf.load_xdf(filepath, dejitter_timestamps=True, select_streams=[{"name": "LaplaceData"}])
        return laplace_streams[0] if laplace_streams else None
    except ValueError as e:
        if "No matching streams found" not in str(e):
            raise
        return None   
    
def calculate_laplace(data):
    ch_name = 'Cz'
    laplace_data = data.copy().pick_channels([ch_name])
    reference_data = data.copy().pick_channels(TARGET_LAPLACE, ordered=False)
    laplace_cz = (reference_data.get_data().sum(axis=0) / len(reference_data.ch_names))
    laplace_data._data -= laplace_cz[np.newaxis, :]
    # logger.info(f"Laplacian Cz shape: {laplace_data.get_data().shape}")
    return laplace_data

def repair_documented_channels(raw, recording):
    if recording not in BAD_EEG_BY_RECORDING:
        logger.warning(
            "%s | no documented channel review; interpolation skipped",
            recording,
        )
        return None

    channels = list(BAD_EEG_BY_RECORDING[recording])
    unknown = sorted(set(channels) - set(raw.ch_names))
    if unknown:
        raise ValueError(f"{recording}: unrecognized bad electrodes: {unknown}")

    if channels:
        raw.set_montage("standard_1020", on_missing="raise")
        raw.info["bads"] = channels.copy()
        raw.interpolate_bads(reset_bads=True, verbose=False)
    return channels

def prepare_protocol(streams, filepath):
    stream = streams["main"]
    marker_stream = streams["marker"]
    preprocessed_stream = streams["preprocessed"]

    try:
        matches, _ = pyxdf.load_xdf(
            filepath,
            dejitter_timestamps=True,
            select_streams=[{"name": "LaplaceData"}],
        )
    except ValueError as exc:
        if "No matching streams found" not in str(exc):
            raise
        matches = []

    laplace_stream = next(iter(matches), None)
    streams["laplace"] = laplace_stream
    has_laplace = laplace_stream is not None

    logger.info(
        "Processing %s as Protocol %s",
        filepath,
        "I" if has_laplace else "II",
    )

    raw = stream2raw(
        stream,
        marker_stream=marker_stream,
        marker_out=marker_out,
    )
    if raw.ch_names != CAP_LABELS:
        raise ValueError(
            f"{filepath}: unexpected EEG channel order after conversion.\n"
            f"Expected: {CAP_LABELS}\n"
            f"Received: {raw.ch_names}"
        )
    repaired_channels = repair_documented_channels(raw, Path(filepath).stem)
    preprocessed_data = stream2raw(
        preprocessed_stream,
        marker_stream=marker_stream,
        marker_out=marker_out,
    )
    logger.info("Main channel names: %s", raw.ch_names)

    sampling_freq = raw.info["sfreq"]
    trial_length = float(marker_stream["info"]["desc"][0]["parameters"][0]["cue_length"][0])
    if has_laplace:
        laplace_raw = stream2raw(laplace_stream, marker_stream=marker_stream, marker_out=marker_out)    
        laplace_data = calculate_laplace(raw.copy())
        plot_data = laplace_raw.copy().pick(["µCz"])
        reference_data = laplace_raw
        reference_picks = [1]
        epoch_length = trial_length
        logger.info(f"trial length {trial_length}")
    else:
        filt_data = raw.copy().filter(l_freq=6, h_freq=30, verbose="WARNING")
        laplace_data = calculate_laplace(filt_data)
        logger.info(f"Protocol II preprocessed channels: {preprocessed_data.ch_names} trial length {trial_length}")
        plot_data = preprocessed_data.copy().pick(["µCz"])
        reference_data = plot_data
        reference_picks = None
        epoch_length = trial_length

    walk_events = mne.events_from_annotations(raw, regexp=classMI)[0]
    relax_events = mne.events_from_annotations(raw, regexp=classrest)[0]

    all_onsets = sorted(
        [event[0] for event in walk_events]
        + [event[0] for event in relax_events]
    )
    if not all_onsets:
        raise ValueError("No MI or Relax events found")

    first_start = all_onsets[0] / sampling_freq
    last_end = all_onsets[-1] / sampling_freq + trial_length

    segment = reference_data.get_data(
        picks=reference_picks,
        tmin=first_start,
        tmax=last_end,
    )
    rv = float(segment.mean())
    if not np.isfinite(rv) or rv == 0:
        raise ValueError(f"Invalid RV: {rv}")

    logger.info("Trial length: %.2f s", trial_length)
    logger.info("Reference value (RV): %.6g", rv)
    logger.info("First trial: %.2f s, last trial ends: %.2f s", first_start, last_end)

    def make_epochs(data, events, duration):
        return mne.Epochs( data, events, event_id=1, tmin=0,  tmax=duration, baseline=None, preload=True)[:10]
    # Raw EEG epochs
    walk_raw_epochs = make_epochs(raw, walk_events, epoch_length)
    relax_raw_epochs = make_epochs(raw, relax_events, epoch_length)
    # print("Raw channels: ", walk_raw_epochs.ch_names)
    # Select channels for all-channel analysis
    # picks = mne.pick_channels( walk_raw_epochs.ch_names,  include=INCLUDE_CHANNELS,  exclude=[], ordered=False)

    # walk_epochs_all = walk_raw_epochs.copy().pick(picks=picks)
    # relax_epochs_all = relax_raw_epochs.copy().pick(picks=picks)
    # logger.info(f"selected channels: {walk_epochs_all.ch_names}")
    missing = [name for name in INCLUDE_CHANNELS if name not in raw.ch_names]
    if missing:
        raise ValueError(f"{filepath}: missing classifier channels: {missing}")

    # Explicit indices preserve the order written in INCLUDE_CHANNELS.
    picks = [raw.ch_names.index(name) for name in INCLUDE_CHANNELS]
    walk_epochs_all = walk_raw_epochs.copy().pick(picks)
    relax_epochs_all = relax_raw_epochs.copy().pick(picks)

    logger.info("Classifier channel order: %s", walk_epochs_all.ch_names)
    # Use half-open trial intervals for classification (MNE includes tmax).
    for epochs in (walk_epochs_all, relax_epochs_all):
        epochs.crop(tmax=epochs.tmax, include_tmax=False)
    onsets = np.sort(np.r_[walk_epochs_all.events[:, 0], relax_epochs_all.events[:, 0]])
    if np.any(np.diff(onsets) < len(walk_epochs_all.times)):
        raise ValueError("Classifier trials overlap in raw samples. Check cue times and epoch_length.")

    band_trials = {}
    for low, high in BANDS:
        # Epochs.filter processes each trial separately.
        filtered = [
            epochs.copy().filter(low, high, picks="eeg", verbose=False).get_data(copy=False)
            for epochs in (walk_epochs_all, relax_epochs_all)
        ]
        band_trials[(low, high)] = np.concatenate(filtered, axis=0)
    # Protocol-specific main epochs
    if laplace_stream is not None:
        walk_epochs = make_epochs(laplace_data, walk_events, epoch_length)
        relax_epochs = make_epochs(laplace_data, relax_events, epoch_length)
    else:
        walk_epochs = walk_raw_epochs
        relax_epochs = relax_raw_epochs
    # Plot epochs (Laplacian or preprocessed Cz)
    walk_plot_events = mne.events_from_annotations( plot_data, regexp=classMI)[0]
    relax_plot_events = mne.events_from_annotations(plot_data, regexp=classrest)[0]
    walk_plot_epochs = make_epochs(plot_data, walk_plot_events, epoch_length)
    relax_plot_epochs = make_epochs(plot_data, relax_plot_events, epoch_length)
    return {"walk_epochs_all": walk_epochs_all, "relax_epochs_all": relax_epochs_all, "walk_epochs": walk_epochs, "relax_epochs": relax_epochs, "band_trials": band_trials,
        "walk_plot_epochs": walk_plot_epochs, "relax_plot_epochs": relax_plot_epochs, "rv": rv, "trial_length": trial_length, "sampling_freq": sampling_freq, "repaired_channels": repaired_channels,}

def calculate_erd_ers(walk_epochs, relax_epochs):
    """Return signed ERD/ERS (%), bounded topoplot contrast, and valid channels."""
    if walk_epochs.ch_names != relax_epochs.ch_names:
        raise ValueError("WALK and RELAX must have the same channels in the same order.")

    sfreq = walk_epochs.info["sfreq"]
    if not np.isclose(sfreq, relax_epochs.info["sfreq"]):
        raise ValueError("WALK and RELAX must have the same sampling frequency.")

    tmin = 0.0
    tmax = min(10.0, walk_epochs.times[-1], relax_epochs.times[-1])

    # Use identical Welch settings and frequency bins for both conditions.
    n_samples = min(
        np.count_nonzero((epochs.times >= tmin) & (epochs.times <= tmax))
        for epochs in (walk_epochs, relax_epochs)
    )
    n_fft = min(1024, n_samples)
    if n_fft < 2:
        raise ValueError("Too few samples in the ERD/ERS analysis interval.")

    def mean_mu_power(epochs):
        spectrum = epochs.compute_psd(
            method="welch",
            fmin=8.0,
            fmax=12.0,
            tmin=tmin,
            tmax=tmax,
            n_fft=n_fft,
            n_per_seg=n_fft,
            n_overlap=n_fft // 2,
            picks="eeg",
            verbose=False,
        )
        psd = spectrum.get_data()             # trials × channels × frequencies
        trial_power = psd.mean(axis=-1)       # trials × channels
        return trial_power.mean(axis=0)       # channels

    walk_power = mean_mu_power(walk_epochs)
    relax_power = mean_mu_power(relax_epochs)

    valid = (
        np.isfinite(walk_power)
        & np.isfinite(relax_power)
        & (walk_power >= 0)
        & (relax_power > 0)
    )
    if not valid.any():
        raise ValueError("No channels have valid WALK and RELAX reference power.")

    erd_ers_percent = np.full(walk_power.shape, np.nan)
    erd_ers_contrast = np.full(walk_power.shape, np.nan)

    w = walk_power[valid]
    r = relax_power[valid]
    erd_ers_percent[valid] = 100.0 * (w - r) / r
    erd_ers_contrast[valid] = (w - r) / (w + r)
    return erd_ers_percent, erd_ers_contrast, valid, walk_power, relax_power

def plot_erd_ers(epochs, erd_ers_norm, valid, output_path, base_name, show = True):
    epochs.set_montage('standard_1020', on_missing='ignore')
    # erd_plot = np.nan_to_num(erd_ers_norm, nan=0.0)
    if not np.all(valid):
        missing = [name for name, ok in zip(epochs.ch_names, valid) if not ok]
        raise ValueError(f"Cannot draw a complete ERD/ERS map. Check channels: {missing}")
    erd_plot = erd_ers_norm  # Second return value: the bounded signed contrast.
    fig, ax = plt.subplots(figsize=(7, 6))
    im, cn = mne.viz.plot_topomap(erd_plot, epochs.info, axes=ax, cmap='RdBu_r',  vlim=(-1, 1),contours=0, mask=~valid,mask_params=dict(marker='x',  markerfacecolor='black', markeredgecolor='black', markersize=10), show=False)
    colorbar = fig.colorbar(im, ax=ax, ticks=[-1, -0.5, 0, 0.5, 1])
    colorbar.set_label("WALK–RELAX µ-power contrast")
    plt.tight_layout()
    fig.savefig(
        Path(output_path) / f"{base_name}_ERD_ERS.png", dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
    with open(Path(output_path) / f"{base_name}_erd_ers.txt","w",encoding="utf-8") as f:
        f.write(f"ERD/ERS:\n{erd_ers_norm}\n")
        f.write(f"sfreq: {epochs.info['sfreq']}\n")
        f.write("ch_names: " + ", ".join(epochs.info["ch_names"]))

def plot_normalized_power(data, output_path, base_name, power_show= True):
    walk_epochs = data["walk_plot_epochs"]
    relax_epochs = data["relax_plot_epochs"]
    rv = data["rv"]
    # Normalize trials
    norm_walk = (walk_epochs.get_data(copy=False) / rv) - 1
    norm_relax = (relax_epochs.get_data(copy=False) / rv) - 1
    # Average trials
    walk_prep = norm_walk.mean(axis=0)
    relax_prep = norm_relax.mean(axis=0)
    sfreq = walk_epochs.info["sfreq"]
    walk_time = np.arange(walk_prep.shape[-1]) / sfreq
    relax_time = np.arange(relax_prep.shape[-1]) / sfreq
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot( relax_time, relax_prep[0],  color="tab:green", linewidth=2, label="Relax")
    ax.plot( walk_time,  walk_prep[0],  color="tab:brown",  linewidth=2, label="Motor Imagery")
    ax.set_xlabel("Time [s]", fontsize=18)
    ax.set_ylabel("Relative µ power", fontsize=18)
    ax.set_ylim(-0.4, 0.4)
    ax.legend(fontsize=16)
    ax.grid(True)
    ax.tick_params(axis='both', labelsize=14)
    fig.savefig(Path(output_path) / f"MIvsRelax_{base_name}.png", dpi=300, bbox_inches='tight')
    if power_show:
        plt.show()
    else:
        plt.close(fig)
    return walk_prep, relax_prep

def compare_rg_fbcsp(walk_epochs, relax_epochs, frequency_bands=None, n_components_candidates=(2, 4, 6), rg_lda_candidates=("auto", 0.1, 0.5), n_permutations = N_PERMUTATIONS, random_state=42, verbose=True,output_path=None,base_name="case", pca_show_figures=True, band_trials = None):    
    # Leakage-controlled nested CV comparison of RG and FBCSP
    if frequency_bands is None:
        frequency_bands = BANDS.copy()
    if not np.isclose(walk_epochs.info["sfreq"], relax_epochs.info["sfreq"]):
        raise ValueError("Different sampling frequencies")
    if walk_epochs.ch_names != relax_epochs.ch_names:
        raise ValueError("Different channel order")
    walk = walk_epochs.get_data(copy=False)[:10]          # ten trials per protocol, no matter which one it is
    relax = relax_epochs.get_data(copy=False)[:10]
    if walk.shape[1:] != relax.shape[1:]:
        raise ValueError("Incompatible EEG trial shapes")
    X = np.concatenate([walk, relax], axis=0)
    cue_samples = np.concatenate([
        walk_epochs.events[:len(walk), 0],
        relax_epochs.events[:len(relax), 0],
    ]).astype(int)
    if band_trials is None:
        raise ValueError(f"{base_name}: FBCSP requires the filtered EEG trials")

    for low, high in frequency_bands:
        band = (low, high)
        if band not in band_trials:
            raise ValueError(
                f"{base_name}: missing filtered band {band}. "
                f"Available bands: {list(band_trials)}"
            )

        actual_shape = band_trials[band].shape
        if actual_shape != X.shape:
            raise ValueError(
                f"{base_name}: band {band} has shape {actual_shape}; "
                f"expected {X.shape} (trials, channels, samples)"
            )
    y = np.concatenate([np.ones(len(walk), dtype=int), np.zeros(len(relax), dtype=int),])
    info = walk_epochs.info.copy()
    sfreq = info["sfreq"]
    window = round(WINDOW_SECONDS * sfreq)
    step = round((1 - WINDOW_OVERLAP) * window)

    if window < 2 or step < 1:
        raise ValueError("Invalid window or step")
    if window > X.shape[-1]:
        raise ValueError("Window longer than a trial")
    if n_permutations < 0:
        raise ValueError("n_permutations must be >= 0")    
    if min(np.bincount(y)) < 5:
        raise ValueError(
            "Too few trials per class for 5-fold CV."
        )

    if min(np.bincount(y)) < 10:
        raise ValueError(
            "Too few trials per class for stratified 90/10 holdout."
        )
    rg_candidates = list(rg_lda_candidates)
    fbcsp_candidates = list(n_components_candidates)
    if not rg_candidates or not fbcsp_candidates:
        raise ValueError("Empty hyperparameter grid")
    if any(not 1 <= int(n) <= X.shape[1] for n in fbcsp_candidates):
        raise ValueError("Invalid CSP component count")
    if any(low <= 0 or high <= low or high >= sfreq / 2 for low, high in frequency_bands):
        raise ValueError("Invalid filter frequency band")
    # These settings match the centered, single-pass FIR filters in this script.
    classifier_bands = [(8.0, 30.0), *frequency_bands]
    edge_samples = 0

    for low, high in classifier_bands:
        coefficients = mne.filter.create_filter(
            data=None,
            sfreq=sfreq,
            l_freq=low,
            h_freq=high,
            method="fir",
            phase="zero",
            fir_design="firwin",
            verbose=False,
        )
        band_margin = (len(coefficients) - 1) // 2
        edge_samples = max(edge_samples, band_margin)

    usable_samples = X.shape[-1] - 2 * edge_samples
    if usable_samples < window:
        raise ValueError(
            f"{base_name}: trial duration is {X.shape[-1] / sfreq:.3f} s. "
            f"Excluding {edge_samples / sfreq:.3f} s at each edge leaves "
            f"too little data for a {window / sfreq:.3f} s window."
        )

    windows_per_trial = 1 + (usable_samples - window) // step
    logger.info(
        "%s | excluded per edge: %d samples (%.3f s) | "
        "window: %.3f s | step: %.3f s | windows per trial: %d",
        base_name,
        edge_samples,
        edge_samples / sfreq,
        window / sfreq,
        step / sfreq,
        windows_per_trial,
    )
    
    methods = {"RG": rg_candidates, "FBCSP": fbcsp_candidates,}
    def make_windows(trials):
        ep = mne.EpochsArray(trials.copy(), info, tmin=0, verbose=False)
        windows, trial_ids = sliding_window_epochs(ep, window, step, edge_samples=edge_samples)
        return windows.get_data(copy=False), trial_ids
    
    ica_cache = {}
    ica_scores_by_split = {}
    def clean_split_with_ica(X_train, X_test, train_idx):
        # Cache belongs to this participant's compare_rg_fbcsp() call.
        # Each distinct training split gets its own ICA.
        key = tuple(int(i) for i in train_idx)

        train_ep = mne.EpochsArray(
            X_train.copy(), info.copy(), tmin=0, baseline=None, verbose=False
        )
        test_ep = mne.EpochsArray(
            X_test.copy(), info.copy(), tmin=0, baseline=None, verbose=False
        )

        if key not in ica_cache:
            # Fit on broadband training trials after removing slow drift.
            fit_ep = train_ep.copy()
            fit_ep.set_montage("standard_1020", on_missing="raise")
            fit_ep.filter(l_freq=1.0, h_freq=None, picks="eeg", verbose=False)

            training_rank = mne.compute_rank(fit_ep, rank=None, verbose=False)["eeg"]
            if training_rank < 2:
                raise ValueError(f"{base_name}: training EEG rank is {training_rank}.")
            
            ica = mne.preprocessing.ICA(
                n_components=min(17, training_rank),
                method="fastica",
                random_state=random_state,
                max_iter="auto",
            )
            ica.fit(fit_ep, picks="eeg", verbose=False)

            # MNE's default muscle scoring uses frequencies up to 45 Hz.
            muscle_idx, muscle_scores = ica.find_bads_muscle(
                fit_ep, verbose=False
            )
            ica.exclude = list(muscle_idx)
            ica_scores_by_split[key] = np.asarray(muscle_scores, dtype=float).copy()
            if INSPECT_ICA and not ica_cache and ica.exclude:
                # Inspect the strongest and weakest flagged candidates in this fit.
                ranked = sorted(ica.exclude, key=lambda i: muscle_scores[i], reverse=True)
                # inspect_ids = list(dict.fromkeys([ranked[0], ranked[-1]]))
                inspect_ids = ranked  # Show all flagged components, highest score first.
                # ica.plot_properties(fit_ep, picks=inspect_ids)
                from matplotlib.text import Text

                for component in inspect_ids:
                    fig = plt.figure(figsize=(7.8, 5.0), dpi=100)
                    grid = fig.add_gridspec(
                        2, 3,
                        left=0.09, right=0.97, bottom=0.12, top=0.87,
                        wspace=0.85, hspace=0.90,
                    )

                    ax_map = fig.add_subplot(grid[0, 0])
                    ax_trials = fig.add_subplot(grid[0, 1:])
                    ax_mean = fig.add_subplot(grid[1, 0])
                    ax_spectrum = fig.add_subplot(grid[1, 1])
                    ax_variance = fig.add_subplot(grid[1, 2])

                    ica.plot_properties(
                        fit_ep,
                        picks=[component],
                        axes=[ax_map, ax_trials, ax_mean, ax_spectrum, ax_variance],
                        show=False,
                    )

                    for item in fig.findobj(match=Text):
                        item.set_fontsize(7)

                    for ax, title in [
                        (ax_map, "Scalp map"),
                        (ax_trials, "Activity by trial"),
                        (ax_mean, "Trial average"),
                        (ax_spectrum, "Power spectrum"),
                        (ax_variance, "Trial variance"),
                    ]:
                        ax.set_title(title, fontsize=8, pad=3)
                        ax.tick_params(labelsize=7, pad=2)

                    fig.suptitle(
                        f"{base_name} | ICA{component:03d} | "
                        f"muscle score {muscle_scores[component]:.3f}",
                        fontsize=10, y=0.98,
                    )

                    plt.show(block=True)  # Close this component to see the next one.
                    plt.close(fig)

                # Compare the signal entering your motor-imagery analysis.
                before = train_ep.copy().pick(["C3", "Cz", "C4"])
                after = ica.apply(train_ep.copy()).pick(["C3", "Cz", "C4"])

                before.filter(8.0, 30.0, verbose=False)
                after.filter(8.0, 30.0, verbose=False)

                original = before.get_data(copy=True)
                cleaned = after.get_data(copy=True)
                removed = original - cleaned

                # Descriptive amplitude change per electrode across trials and time.
                for ch, name in enumerate(before.ch_names):
                    rms_before = np.sqrt(np.mean(original[:, ch, :] ** 2))
                    rms_after = np.sqrt(np.mean(cleaned[:, ch, :] ** 2))
                    rms_removed = np.sqrt(np.mean(removed[:, ch, :] ** 2))

                    print(
                        f"{name} | before={rms_before * 1e6:.2f} µV | "
                        f"after={rms_after * 1e6:.2f} µV | "
                        f"removed waveform={rms_removed * 1e6:.2f} µV"
                    )
                # Original broadband training data, then restricted to the band of interest.
                cz_before = train_ep.copy().pick(["Cz"]).filter(8.0, 30.0, verbose=False)
                cz_original = cz_before.get_data(copy=True)

                cz_effects = []
                for component in ica.exclude:
                    # Use a copy because the fitted ICA already lists all seven exclusions.
                    single_ica = ica.copy()
                    single_ica.exclude = [component]

                    one_removed = single_ica.apply(train_ep.copy(), verbose=False)
                    one_removed.pick(["Cz"]).filter(8.0, 30.0, verbose=False)

                    difference = cz_original - one_removed.get_data(copy=False)
                    rms_uv = 1e6 * np.sqrt(np.mean(difference ** 2))
                    cz_effects.append((component, rms_uv))

                print("\nEffect of each flagged component on Cz, 8–30 Hz:")
                for component, rms_uv in sorted(cz_effects, key=lambda item: item[1], reverse=True):
                    print(
                        f"ICA{component:03d} | muscle score={muscle_scores[component]:.3f} | "
                        f"Cz removed-waveform RMS={rms_uv:.2f} µV"
                    )

                top_cz = sorted(cz_effects, key=lambda item: item[1], reverse=True)[:2]
                for component, rms_uv in top_cz:
                    print(f"Inspecting ICA{component:03d}: Cz change = {rms_uv:.2f} µV")
                    ica.plot_properties(fit_ep, picks=[component])
            ica_cache[key] = ica

            logger.info(
                "%s | ICA training trials=%s | muscle components=%s | scores=%s",
                base_name,
                key,
                ica.exclude,
                np.round(muscle_scores, 3).tolist(),
            )

        ica = ica_cache[key]
        if ica.exclude:
            ica.apply(train_ep, verbose=False)
            ica.apply(test_ep, verbose=False)

        return train_ep, test_ep
    def predict(method, X_train, y_train, X_test, y_test, parameter,
                *, train_idx, test_idx, plot_training_features=False):
        train_clean, test_clean = clean_split_with_ica(X_train, X_test, train_idx)

        if plot_training_features and method == "RG":
            final_key = tuple(int(i) for i in train_idx)
            final_ica = ica_cache[final_key]
            excluded = sorted(int(i) for i in final_ica.exclude)
            retained = [
                i for i in range(final_ica.n_components_)
                if i not in excluded
            ]

            print(f"\n{base_name} | FINAL ICA fitted on {len(train_idx)} trials")
            print(f"Excluded ICA components: {excluded}")
            print(f"Retained fitted ICA components: {retained}")
            print(f"Cleaned development EEG shape: {train_clean.get_data(copy=False).shape}")
            print(f"Channel order: {train_clean.ch_names}")

            np.savez_compressed(
                Path(output_path) / f"{base_name}_final_ica_development_eeg.npz",
                before_ica=X_train,
                after_ica=train_clean.get_data(copy=False),
                trial_ids=np.asarray(train_idx),
                trial_labels=np.asarray(y_train),
                channel_names=np.asarray(train_clean.ch_names),
                sfreq=float(train_clean.info["sfreq"]),
                excluded=np.asarray(excluded, dtype=int),
                retained=np.asarray(retained, dtype=int),
            )
        if method == "RG":
            train_clean.filter(8.0, 30.0, picks="eeg", verbose=False)
            test_clean.filter(8.0, 30.0, picks="eeg", verbose=False)

            train_windows, train_ids = make_windows(train_clean.get_data(copy=False))
            test_windows, test_ids = make_windows(test_clean.get_data(copy=False))
            y_train_win = y_train[train_ids]
            
            # train_windows, train_ids = make_windows(X_train)
            # test_windows, test_ids = make_windows(X_test)
            # y_train_win = y_train[train_ids]
            F_train, reference = riemann(train_windows, reference=None, cov_shrinkage=0.1)
            F_test, _ = riemann(test_windows, reference=reference,cov_shrinkage=0.1)
            clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=parameter))
            clf.fit(F_train, y_train_win)
            # pred_windows = clf.predict(F_test)
        elif method == "FBCSP":
            features_train = []
            features_test = []
            train_ids_reference = None
            test_ids_reference = None
            for low, high in frequency_bands:
                # Select trials from the EEG already filtered in prepare_protocol().
                train_band = train_clean.copy().filter(low, high, picks="eeg", verbose=False)
                test_band = test_clean.copy().filter(low, high, picks="eeg", verbose=False)
                train_win, train_ids = make_windows(train_band.get_data(copy=False))
                test_win, test_ids = make_windows(test_band.get_data(copy=False))

                # train_ep = mne.EpochsArray(X_train.copy(), info, tmin=0, verbose=False)
                # test_ep = mne.EpochsArray(X_test.copy(), info,tmin=0, verbose=False)
                # train_ep.filter(low, high, verbose=False)
                # test_ep.filter(low, high, verbose=False)
                # train_win, train_ids = (sliding_window_epochs(train_ep, window, step))
                # test_win, test_ids = (sliding_window_epochs(test_ep, window, step))
                if train_ids_reference is None:
                    train_ids_reference = train_ids
                    test_ids_reference = test_ids
                else:
                    if not np.array_equal(train_ids_reference, train_ids):
                        raise ValueError("Training windows misaligned")
                    if not np.array_equal( test_ids_reference, test_ids):
                        raise ValueError("Test windows misaligned")
                y_train_win = y_train[train_ids]

                for label in np.unique(y_train_win):
                    class_windows = train_win[y_train_win == label]
                    if not np.isfinite(class_windows).all() or not np.any(class_windows):
                        raise ValueError(
                            f"{base_name} | FBCSP | {low}-{high} Hz | "
                            f"class {label}: non-finite or entirely zero training data"
                        )

                csp = CSP(
                    n_components=int(parameter),
                    reg=0.1,
                    rank="full",
                    log=True,
                    norm_trace=True,
                )
                F_train_band = csp.fit_transform(train_win, y_train_win)
                F_test_band = csp.transform(test_win)
                features_train.append(F_train_band)
                features_test.append(F_test_band)
            F_train = np.concatenate(features_train, axis=1)
            F_test = np.concatenate(features_test, axis=1)
            test_ids = test_ids_reference
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(F_train, y_train_win)
            # pred_windows = clf.predict(F_test)
        else:
            raise ValueError("Unknown method")
        if plot_training_features:
            if method == "RG":
                # RG uses a fitted StandardScaler followed by LDA.
                lda_train = clf.named_steps["standardscaler"].transform(F_train)
                lda_test = clf.named_steps["standardscaler"].transform(F_test)
            else:
                # FBCSP passes its concatenated CSP features directly to LDA.
                lda_train = F_train
                lda_test = F_test

            print(
                f"{base_name} | {method} | selected parameter={parameter} | "
                f"LDA training input={lda_train.shape} | "
                f"LDA test input={lda_test.shape}"
            )

            np.savez_compressed(
                Path(output_path) / f"{base_name}_{method}_final_lda_inputs.npz",
                X_train_lda=lda_train,
                X_test_lda=lda_test,
                y_train_windows=y_train_win,
                y_test_windows=y_test[test_ids],
                train_window_trial_ids=np.asarray(train_idx)[train_ids],
                test_window_trial_ids=np.asarray(test_idx)[test_ids],
            )
            plot_final_pca(
                method=method,
                F_train=F_train,
                y_train_windows=y_train_win,
                output_path=output_path,
                base_name=base_name,
                show=pca_show_figures,
            )
        return clf.predict(F_test), y_test[test_ids], test_idx[test_ids]

    def save_final_predictions(method, parameter, test_idx, trial_ids, truth, prediction, expected_cm):
        trial_ids = np.asarray(trial_ids, dtype=int)
        truth = np.asarray(truth, dtype=int)
        prediction = np.asarray(prediction, dtype=int)

        if not (trial_ids.shape == truth.shape == prediction.shape):
            raise ValueError("Test trial IDs, labels, and predictions differ in shape.")

        if set(trial_ids) != set(test_idx):
            raise ValueError("The scored trial IDs differ from the held-out IDs.")

        if not np.array_equal(truth, y[trial_ids]):
            raise ValueError("A test-window label differs from its parent trial.")

        rows = []
        trial_rows = []
        for trial_id in test_idx:
            positions = np.flatnonzero(trial_ids == trial_id)

            if len(positions) != windows_per_trial:
                raise ValueError(
                    f"{base_name} | {method} | trial {trial_id}: "
                    f"expected {windows_per_trial} windows, got {len(positions)}."
                )

            trial_truth = int(truth[positions[0]])
            trial_predictions = prediction[positions]
            n_windows = int(positions.size)
            n_correct = int(np.count_nonzero(trial_predictions == trial_truth))

            trial_rows.append({
                "recording": base_name,
                "method": method,
                "selected_parameter": parameter,
                "trial_id": int(trial_id),
                "cue_sample": int(cue_samples[trial_id]),
                "true_class": "WALK" if trial_truth == 1 else "RELAX",
                "n_windows": n_windows,
                "n_predicted_relax": int(np.count_nonzero(trial_predictions == 0)),
                "n_predicted_walk": int(np.count_nonzero(trial_predictions == 1)),
                "n_correct_windows": n_correct,
                "within_trial_window_accuracy": n_correct / n_windows,
            })

            for k, pos in enumerate(positions):
                start = edge_samples + k * step
                rows.append({
                    "recording": base_name,
                    "method": method,
                    "selected_parameter": parameter,
                    "trial_id": int(trial_id),
                    "cue_sample": int(cue_samples[trial_id]),
                    "window_index": k,
                    "start_sample_from_cue": start,
                    "stop_sample_from_cue_exclusive": start + window,
                    "start_s_from_cue": start / sfreq,
                    "stop_s_from_cue_exclusive": (start + window) / sfreq,
                    "true_label": int(truth[pos]),
                    "predicted_label": int(prediction[pos]),
                })

        reconstructed = confusion_matrix(
            [row["true_label"] for row in rows],
            [row["predicted_label"] for row in rows],
            labels=[0, 1],
        )
        np.testing.assert_array_equal(reconstructed, expected_cm)

        path = Path(output_path) / f"{base_name}_{method}_test_windows.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if sum(row["n_correct_windows"] for row in trial_rows) != int(np.trace(expected_cm)):
            raise ValueError("Per-trial correct counts disagree with the window confusion matrix.")

        trial_path = Path(output_path) / f"{base_name}_{method}_test_trials.csv"
        with trial_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(trial_rows[0]))
            writer.writeheader()
            writer.writerows(trial_rows)
            
    def evaluate_holdout(y_labels, plot_development=True):
        all_indices = np.arange(len(X))
        dev_idx, test_idx = train_test_split(
            all_indices, test_size=2, stratify=y_labels, random_state=random_state
        )
        X_dev, y_dev = X[dev_idx], y_labels[dev_idx]
        X_test, y_test = X[test_idx], y_labels[test_idx]
        def describe_trials(indices):
            indices = np.asarray(indices, dtype=int)
            labels = y_labels[indices]
            n_walk = np.count_nonzero(labels == 1)
            n_relax = np.count_nonzero(labels == 0)
            return (
                f"{indices.size} trials "
                f"(WALK={n_walk}, RELAX={n_relax}), "
                f"IDs={np.sort(indices).tolist()}"
            )
                        
        print("\n" + "=" * 65)
        print("INDEPENDENT HOLDOUT SPLIT")
        print("=" * 65)
        print(f"Development trials: {len(dev_idx)} (90%)")
        print(f"Independent test trials: {len(test_idx)} (10%)")

        # --------------------------------------------------
        # 2. Five-fold CV on development data
        # --------------------------------------------------
        repetitions = []
        for repeat in range(10):
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state + repeat)
            repetitions.append(list(cv.split(dev_idx, y_dev)))

        if verbose and plot_development:
            print(f"\n{base_name} | trial allocation")
            print(f"Available for development: {describe_trials(dev_idx)}")
            print(f"Reserved for final test:   {describe_trials(test_idx)}")

            for repeat_no, folds in enumerate(repetitions, start=1):
                for fold_no, (train_pos, val_pos) in enumerate(folds, start=1):
                    # train_pos and val_pos index the 18 development trials.
                    # Convert them back to the original participant trial IDs.
                    train_ids = dev_idx[train_pos]
                    val_ids = dev_idx[val_pos]

                    print(f"\nRepeat {repeat_no:02d} | Fold {fold_no}")
                    print(f"  Training:   {describe_trials(train_ids)}")
                    print(f"  Validation: {describe_trials(val_ids)}")

            print(f"\n{base_name} | final model after tuning")
            print(f"  Training:   {describe_trials(dev_idx)}")
            print("  Validation: 0 trials (tuning completed)")
            print(f"  Testing:    {describe_trials(test_idx)}")

        results = {}
        for method, candidates in methods.items():
            repeat_scores = {}
            candidate_folds = {}
            for candidate in candidates:
                repeat_scores[candidate] = []
                candidate_folds[candidate] = []
                for repeat, folds in enumerate(repetitions, start=1):
                    print(
                        f"{base_name} | {method} | parameter={candidate} | "
                        f"repetition {repeat}/{len(repetitions)}",
                        flush=True,
                    )
                    truths, predictions = [], []
                    for train, val in folds:
                        pred, truth, _ = predict(
                            method, X_dev[train], y_dev[train], X_dev[val], y_dev[val],
                            candidate, train_idx=dev_idx[train], test_idx=dev_idx[val],
                        )
                        candidate_folds[candidate].append(balanced_accuracy_score(truth, pred))
                        truths.append(truth)
                        predictions.append(pred)
                    repeat_scores[candidate].append(balanced_accuracy_score(
                        np.concatenate(truths), np.concatenate(predictions)
                    ))
            parameter_scores = {p: float(np.mean(scores)) for p, scores in repeat_scores.items()}
            best_parameter = max(candidates, key=parameter_scores.get)
            dev_cv_mean_bacc = float(parameter_scores[best_parameter])
            dev_cv_repeat_sd_bacc = float(
                np.std(repeat_scores[best_parameter], ddof=1)
            )
            fold_scores = candidate_folds[best_parameter]
            # Retained for the original CSV columns; selection uses repetition means.
            fold_parameters = [
                max(candidates, key=lambda p: candidate_folds[p][i])
                for i in range(len(fold_scores))
            ]
            # 4. Refit on the entire 90% development dataset
            # --------------------------------------------------
            pred_test, y_test_windows, window_trial_ids = predict(
                method,
                X_dev, y_dev,
                X_test, y_test,
                best_parameter,
                train_idx=dev_idx,
                test_idx=test_idx,
                plot_training_features=(
                    plot_development and output_path is not None
                ),
            )
            
            if verbose and plot_development:
                scored_ids, counts = np.unique(
                    window_trial_ids, return_counts=True
                )
                print(f"\n{base_name} | {method} | final test coverage")
                print(f"  Assigned test trials: {len(test_idx)}")
                print(f"  Scored test trials:   {len(scored_ids)}")
                print(f"  Scored test windows:  {len(pred_test)}")

                for trial_id, n_windows in zip(scored_ids, counts):
                    label = "WALK" if y_labels[trial_id] == 1 else "RELAX"
                    print(f"  Trial {trial_id} ({label}): {n_windows} windows")

                missing = np.setdiff1d(test_idx, scored_ids)
                if missing.size:
                    print(f"  Test trials with no predictions: {missing.tolist()}")

            # --------------------------------------------------
            # 5. Independent 10% test evaluation
            # --------------------------------------------------
            # Independent test metrics calculated per EEG window
            acc = accuracy_score(y_test_windows, pred_test)
            bacc = balanced_accuracy_score(y_test_windows, pred_test)
            kappa = cohen_kappa_score(y_test_windows, pred_test)

            cm = confusion_matrix(
                y_test_windows,
                pred_test,
                labels=[0, 1]
            )

            if plot_development and output_path is not None:
                save_final_predictions(
                    method=method,
                    parameter=best_parameter,
                    test_idx=test_idx,
                    trial_ids=window_trial_ids,
                    truth=y_test_windows,
                    prediction=pred_test,
                    expected_cm=cm,
                )

            tn, fp, fn, tp = cm.ravel()

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            specificity = tn / (tn + fp) if tn + fp else 0.0

            results[method] = {
                "accuracy": float(acc),
                "balanced_accuracy": float(bacc),
                "dev_cv_mean_bacc": dev_cv_mean_bacc,
                "dev_cv_repeat_sd_bacc": dev_cv_repeat_sd_bacc,
                "kappa": float(kappa),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
                "confusion_matrix": cm,
                "cv_fold_scores": np.asarray(fold_scores),
                "cv_fold_parameters": fold_parameters,
                "cv_parameter_scores": parameter_scores,
                "best_parameter": best_parameter,
                "y_test": y_test_windows.copy(),
                "test_window_trial_ids": window_trial_ids.copy(),
                "cv_repeat_scores": repeat_scores,
                "y_pred": pred_test.copy(),
                "y_test_trials": y_test.copy(),
                "test_indices": test_idx.copy(),
                "development_indices": dev_idx.copy()
            }

            print(f"\n{method} FINAL INDEPENDENT TEST RESULTS")
            print(f"Accuracy:          {acc:.4f}")
            print(f"Balanced accuracy: {bacc:.4f}")
            print(f"Kappa:             {kappa:.4f}")
            print(f"Precision:         {precision:.4f}")
            print(f"Recall:            {recall:.4f}")
            print(f"Specificity:       {specificity:.4f}")
            print("Window confusion matrix (rows=true, columns=predicted; RELAX, WALK):")
            print(cm)

        if plot_development and output_path is not None:
            final_key = tuple(int(i) for i in dev_idx)
            final_ica = ica_cache[final_key]
            results["final_ica"] = final_ica
            scores = ica_scores_by_split[final_key]
            excluded = set(final_ica.exclude)

            if INSPECT_ICA:
                print(f"\nICA inspection: {base_name}")
                print("Total components:", final_ica.n_components_)
                print("Excluded components:", final_ica.exclude)

                final_ica.copy().plot_components(
                    picks=range(final_ica.n_components_),
                    ch_type="eeg",
                    show=True
                )
                plt.show(block=True)

            path = Path(output_path) / f"{base_name}_final_ica.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "component",
                    "muscle_score",
                    "excluded",
                    "development_trial_ids",
                ])

                for index, score in enumerate(scores):
                    writer.writerow([
                        f"ICA{index:03d}",
                        float(score),
                        int(index in excluded),
                        " ".join(map(str, dev_idx)),
                    ])

        return results
        
    def extract_train_validation_features(
        method, X_train, y_train, X_val, y_val
    ):
        """
        Fit feature extraction on training windows only.
        Transform validation windows using training-fitted parameters.
        """

        if method == "RG":

            train_windows, train_ids = make_windows(X_train)
            val_windows, val_ids = make_windows(X_val)

            y_train_windows = y_train[train_ids]

            F_train, reference = riemann(
                train_windows,
                reference=None,
                cov_shrinkage=0.1
            )

            F_val, _ = riemann(
                val_windows,
                reference=reference,
                cov_shrinkage=0.1
            )

        elif method == "FBCSP":

            features_train = []
            features_val = []

            train_ids_reference = None
            val_ids_reference = None

            for low, high in frequency_bands:

                train_ep = mne.EpochsArray(X_train.copy(), info, tmin=0, verbose=False)
                val_ep = mne.EpochsArray(X_val.copy(), info, tmin=0, verbose=False)
                train_ep.filter(low, high, verbose=False)
                val_ep.filter(low, high, verbose=False)
                train_win, train_ids = sliding_window_epochs( train_ep, window, step, edge_samples=edge_samples)
                val_win, val_ids = sliding_window_epochs( val_ep, window, step, edge_samples=edge_samples)
                if train_ids_reference is None:
                    train_ids_reference = train_ids.copy()
                    val_ids_reference = val_ids.copy()

                if not np.array_equal(
                    train_ids_reference, train_ids
                ):
                    raise ValueError("Training windows misaligned")

                if not np.array_equal(
                    val_ids_reference, val_ids
                ):
                    raise ValueError("Validation windows misaligned")

                y_train_windows = y_train[train_ids]

                csp = CSP(
                    n_components=4,
                    log=True,
                    norm_trace=True,
                    reg="ledoit_wolf"
                )

                F_train_band = csp.fit_transform(
                    train_win.get_data(),
                    y_train_windows
                )

                F_val_band = csp.transform(
                    val_win.get_data()
                )

                features_train.append(F_train_band)
                features_val.append(F_val_band)

            F_train = np.concatenate(features_train, axis=1)
            F_val = np.concatenate(features_val, axis=1)

            train_ids = train_ids_reference
            val_ids = val_ids_reference

        else:
            raise ValueError("Unknown method")

        y_train_features = y_train[train_ids]
        y_val_features = y_val[val_ids]

        return (
            F_train,
            F_val,
            y_train_features,
            y_val_features
        )

    def extract_full_training_features(method, X_train, y_train):
        if method == "RG":
            train_windows, train_ids = make_windows(X_train)
            y_train_windows = y_train[train_ids]
            F_train, reference = riemann( train_windows, reference=None, cov_shrinkage=0.1)
        elif method == "FBCSP":
            features_train = []
            train_ids_reference = None
            for low, high in frequency_bands:
                train_ep = mne.EpochsArray(X_train.copy(), info, tmin=0, verbose=False)
                train_ep.filter(low, high, verbose=False)
                train_win, train_ids = sliding_window_epochs(train_ep, window, step, edge_samples=edge_samples)
                if train_ids_reference is None:
                    train_ids_reference = train_ids.copy()
                elif not np.array_equal(train_ids_reference, train_ids):
                    raise ValueError("Training windows misaligned")
                y_train_windows = y_train[train_ids]

                csp = CSP(n_components=4, log=True, norm_trace=True, reg="ledoit_wolf")

                F_band = csp.fit_transform(
                    train_win.get_data(),
                    y_train_windows
                )

                features_train.append(F_band)

            F_train = np.concatenate(features_train, axis=1)

        else:
            raise ValueError("Unknown method")

        return F_train, y_train_windows

    def plot_final_pca(
        method,
        F_train,
        y_train_windows,
        output_path=None,
        base_name="case",
        show=True,
    ):
        scaler = StandardScaler()
        F_train_scaled = scaler.fit_transform(F_train)

        pca = PCA(n_components=2)
        X_train_pca = pca.fit_transform(F_train_scaled)
        explained = pca.explained_variance_ratio_ * 100

        # Publication-style formatting
        plt.rcParams.update({
            "font.family": "Times New Roman",
            "font.size": 19,
            "axes.labelsize": 19,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 19,
            "axes.linewidth": 1.2,
            "figure.dpi": 300,
            "savefig.dpi": 300
        })

        classes = {
            0: ("Relax", "green"),
            1: ("Walk MI", "brown")
        }

        fig, ax = plt.subplots(figsize=(8, 7))

        for class_id, (class_name, color) in classes.items():

            mask = y_train_windows == class_id

            ax.scatter(
                X_train_pca[mask, 0],
                X_train_pca[mask, 1],
                c=color,
                label=class_name,
                alpha=0.75,
                s=65,
                edgecolors="black",
                linewidths=0.5
            )

        # Axis labels with explained variance
        ax.set_xlabel(
            f"PC1 ({explained[0]:.2f}%)",
            fontsize=22
        )

        ax.set_ylabel(
            f"PC2 ({explained[1]:.2f}%)",
            fontsize=22
        )

        # No title
        ax.legend(
            loc="best",
            frameon=True,
            fontsize=19
        )

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=15,
            width=1.2,
            length=5
        )

        ax.grid(False)

        fig.tight_layout()
        # --------------------------------------------------
        # Save figure
        # --------------------------------------------------

        if output_path is not None:

            os.makedirs(output_path, exist_ok=True)

            filename = os.path.join(
                output_path,
                f"{base_name}_{method}_Final_Training_PCA.png"
            )

            fig.savefig(
                filename,
                dpi=300,
                bbox_inches="tight",
                facecolor="white"
            )

            print(f"\n[FINAL PCA] Figure saved successfully:")
            print(filename)

        else:
            print("[FINAL PCA] WARNING: output_path is None. Figure not saved.")

        # --------------------------------------------------
        # Display figure
        # --------------------------------------------------

        if show:
            plt.show()
        else:
            plt.close(fig)
        return X_train_pca, explained

    def plot_cv_pca(
        method,
        X_dev,
        y_dev,
        cv_splits,
        output_path=None,
        base_name="case",
        show=True
    ):

        fig, axes = plt.subplots(
            nrows=5,
            ncols=2,
            figsize=(15, 25),
            constrained_layout=True
        )

        classes = {
            0: ("Relax", "blue"),
            1: ("Walk MI", "red")
        }

        explained_variances = []

        for fold, (train_idx, val_idx) in enumerate(
            cv_splits, start=1
        ):

            # Use EXACTLY the same CV indices as evaluation
            X_train = X_dev[train_idx]
            y_train = y_dev[train_idx]

            X_val = X_dev[val_idx]
            y_val = y_dev[val_idx]

            # Extract features using training-fitted feature extraction
            (
                F_train,
                F_val,
                y_train_features,
                y_val_features
            ) = extract_train_validation_features(
                method,
                X_train,
                y_train,
                X_val, y_val
            )

            # ------------------------------------------
            # DEBUG: Check class distribution in PCA data
            # ------------------------------------------
            print(f"\n{method} | Fold {fold}")

            print(
                "Training PCA window labels:",
                np.unique(y_train_features, return_counts=True)
            )

            print(
                "Validation PCA window labels:",
                np.unique(y_val_features, return_counts=True)
            )

            # Fit scaler ONLY on training features
            scaler = StandardScaler()

            F_train_scaled = scaler.fit_transform(F_train)
            F_val_scaled = scaler.transform(F_val)

            # Fit PCA ONLY on training features
            pca = PCA(n_components=2)

            X_train_pca = pca.fit_transform(F_train_scaled)

            # Transform validation using the SAME PCA
            X_val_pca = pca.transform(F_val_scaled)

            explained = pca.explained_variance_ratio_ * 100
            explained_variances.append(explained)

            # ------------------------------------------
            # Plot training and validation distributions
            # ------------------------------------------
            datasets = [
                (
                    axes[fold - 1, 0],
                    X_train_pca,
                    y_train_features,
                    f"Fold {fold} - Training (80%)"
                ),
                (
                    axes[fold - 1, 1],
                    X_val_pca,
                    y_val_features,
                    f"Fold {fold} - Validation (20%)"
                )
            ]

            for ax, X_pca, labels, title in datasets:

                for class_id, (class_name, color) in classes.items():

                    mask = labels == class_id

                    ax.scatter(
                        X_pca[mask, 0],
                        X_pca[mask, 1],
                        c=color,
                        label=class_name,
                        alpha=0.65,
                        s=15
                    )

                ax.set_title(title, fontsize=11)

                ax.set_xlabel(
                    f"PC1 ({explained[0]:.2f}%)"
                )

                ax.set_ylabel(
                    f"PC2 ({explained[1]:.2f}%)"
                )

                ax.grid(alpha=0.25)
                ax.legend(fontsize=12)

            print(
                f"{method} | Fold {fold} | "
                f"Training windows: {len(y_train_features)} | "
                f"Validation windows: {len(y_val_features)} | "
                f"Explained variance: {pca.explained_variance_ratio_.sum() * 100:.2f}%"
            )

        fig.suptitle(
            f"{method} - PCA across 5-fold cross-validation",
            fontsize=17,
            fontweight="bold"
        )

        if output_path is not None:

            os.makedirs(output_path, exist_ok=True)

            filename = os.path.join(
                output_path,
                f"{base_name}_{method}_5fold_PCA.png"
            )

            fig.savefig(
                filename,
                dpi=300,
                bbox_inches="tight"
            )

            print(f"Saved PCA figure: {filename}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return np.asarray(explained_variances)
    
    # results = evaluate(y, store_predictions=True)
    logger.info(
        "%s | requested permutations=%d | output=%s",
        base_name, n_permutations, output_path,
    )
    results = evaluate_holdout(y)
    # Optional permutation test:
    results["n_permutations_completed"] = 0

    if n_permutations == 0:
        return results

    if output_path is None:
        raise ValueError("An output folder is required to save permutation results.")

    checkpoint = (
        Path(output_path)
        / f"{base_name}_permutations_seed{random_state}.csv"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "permutation_id",
        "RG_balanced_accuracy",
        "FBCSP_balanced_accuracy",
    ]
    completed_rows = []

    # Restore completed permutations and verify that their IDs are consecutive.
    if checkpoint.exists():
        with checkpoint.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != fieldnames:
                raise ValueError(f"Unexpected checkpoint columns in {checkpoint}")

            for expected_id, row in enumerate(reader, start=1):
                if int(row["permutation_id"]) != expected_id:
                    raise ValueError(f"Missing or duplicate permutation ID in {checkpoint}")

                for method in ("RG", "FBCSP"):
                    score = float(row[f"{method}_balanced_accuracy"])
                    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                        raise ValueError(f"Invalid {method} score in {checkpoint}")

                completed_rows.append(row)

    rng = np.random.default_rng(random_state)

    # Replay the inexpensive label draws so the next permutation is exactly
    # the one an uninterrupted run would have generated.
    for _ in range(len(completed_rows)):
        rng.permutation(y)

    for permutation_id in range(len(completed_rows) + 1, n_permutations + 1):
        y_perm = rng.permutation(y)

        ica_cache.clear()
        ica_scores_by_split.clear()

        logger.info(
            "%s | starting permutation %d/%d",
            base_name, permutation_id, n_permutations,
        )

        perm_results = evaluate_holdout(y_perm, plot_development=False)

        row = {"permutation_id": permutation_id}
        for method in ("RG", "FBCSP"):
            score = float(perm_results[method]["balanced_accuracy"])
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"{base_name}: invalid {method} score at permutation {permutation_id}"
                )
            row[f"{method}_balanced_accuracy"] = score

        completed_rows.append(row)

        # Replace the checkpoint only after the new file is fully written.
        temporary = checkpoint.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(completed_rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, checkpoint)

    # If a larger checkpoint exists, use the first requested permutations.
    used_rows = completed_rows[:n_permutations]
    for method in ("RG", "FBCSP"):
        null = np.asarray(
            [float(row[f"{method}_balanced_accuracy"]) for row in used_rows],
            dtype=float,
        )
        observed = results[method]["balanced_accuracy"]
        results[method]["permutation_scores"] = null
        results[method]["p_value"] = (
            1 + np.count_nonzero(null >= observed)
        ) / (len(null) + 1)

    results["n_permutations_completed"] = len(used_rows)
    return results

def process_participant(filepath, protocol, group_type):
    filepath = Path(filepath)
    base_name = filepath.stem
    output_path = RESULTS_FOLDER
    # logger.info("\n" + "=" * 70)
    # logger.info(f"Participant: {base_name}")
    # logger.info(f"Protocol: {protocol}")
    # logger.info(f"Group: {group_type}")
    # logger.info("=" * 70)
    print(f"Participant: {base_name}")
    print(f"Protocol: {protocol}")
    print(f"Group: {group_type}")
    # LOAD XDF
    streams, fileheader = load_xdf_streams(filepath, protocol)
    
    data = prepare_protocol(streams, filepath)
    # logger.info(f"received data from prepare_protocol(): {data}")
    # SHARED ANALYSIS
    walk_epochs = data["walk_epochs_all"]
    relax_epochs = data["relax_epochs_all"]
    logger.info(f"walk shape {walk_epochs._data.shape} relax shape {relax_epochs._data.shape} ")
    results = compare_rg_fbcsp( walk_epochs, relax_epochs, n_permutations=N_PERMUTATIONS, random_state=42,output_path=output_path,base_name=base_name, pca_show_figures=False, band_trials=data["band_trials"],)

    if ERD_ERS:

        final_ica = results["final_ica"]

        walk_map_epochs = walk_epochs.copy()
        relax_map_epochs = relax_epochs.copy()

        if final_ica.exclude:
            final_ica.apply(walk_map_epochs, verbose=False)
            final_ica.apply(relax_map_epochs, verbose=False)

        percent, contrast, valid, walk_power, relax_power = calculate_erd_ers(
            walk_epochs, relax_epochs
        )

        plot_erd_ers(
            walk_epochs, contrast, valid,
            output_path, base_name, show=False,
        )

        path = Path(output_path) / f"{base_name}_erd_ers_channels.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "channel",
                "walk_mean_psd_8_12_Hz",
                "relax_mean_psd_8_12_Hz",
                "erd_ers_percent_relative_to_relax",
                "bounded_walk_relax_contrast",
                "valid",
                "interpolated",
            ])

            for i, name in enumerate(walk_epochs.ch_names):
                writer.writerow([
                    name,
                    walk_power[i],
                    relax_power[i],
                    percent[i],
                    contrast[i],
                    bool(valid[i]),
                    ("unreviewed" if data["repaired_channels"] is None else name in data["repaired_channels"]),
                ])
    # Normalized power
    plot_normalized_power(data, output_path, base_name, power_show = False)
    # CLASSIFIERS
    
    rg_results = results["RG"]
    fbcsp_results = results["FBCSP"]
    
    print("\n========== RG RESULTS ==========")
    print(f"Accuracy: {rg_results['accuracy']:.3f}")
    print(f"Balanced accuracy: {rg_results['balanced_accuracy']:.3f}")
    print(f"Kappa: {rg_results['kappa']:.3f}")
    print(f"Precision: {rg_results['precision']:.3f}")
    print(f"Recall: {rg_results['recall']:.3f}")
    print(f"Specificity: {rg_results['specificity']:.3f}")
    print("Window confusion matrix (rows=true, columns=predicted; RELAX, WALK):")
    print(rg_results["confusion_matrix"])
    print("Best parameter:", rg_results["best_parameter"])

    print("\n========== FBCSP RESULTS ==========")
    print(f"Accuracy: {fbcsp_results['accuracy']:.3f}")
    print(f"Balanced accuracy: {fbcsp_results['balanced_accuracy']:.3f}")
    print(f"Kappa: {fbcsp_results['kappa']:.3f}")
    print(f"Precision: {fbcsp_results['precision']:.3f}")
    print(f"Recall: {fbcsp_results['recall']:.3f}")
    print(f"Specificity: {fbcsp_results['specificity']:.3f}")
    print("Window confusion matrix (rows=true, columns=predicted; RELAX, WALK):")
    print(fbcsp_results["confusion_matrix"])
    print("Best parameter:", fbcsp_results["best_parameter"])
    return results

def get_most_selected_parameter(parameters):
    if not parameters:
        return np.nan
    counts = Counter(parameters)
    return counts.most_common(1)[0][0]

def extract_metrics_row(participant, protocol, group_type, results):
    rg = results["RG"]
    fbcsp = results["FBCSP"]
    rg_trial_ids = np.asarray(rg["test_window_trial_ids"])
    fbcsp_trial_ids = np.asarray(fbcsp["test_window_trial_ids"])
    if not np.array_equal(rg_trial_ids, fbcsp_trial_ids):
        raise ValueError(f"{participant}: RG and FBCSP test-window trial IDs differ.")
    if not np.array_equal(rg["y_test"], fbcsp["y_test"]):
        raise ValueError(f"{participant}: RG and FBCSP test-window labels differ.")
    
    rg_cm = np.asarray(rg["confusion_matrix"])
    fbcsp_cm = np.asarray(fbcsp["confusion_matrix"])
    rg_tn, rg_fp, rg_fn, rg_tp = rg_cm.ravel()
    fb_tn, fb_fp, fb_fn, fb_tp = fbcsp_cm.ravel()
    best_csp = fbcsp.get("best_parameter", np.nan)
    # Calculate percentile if permutation results exist.
    fbcsp_null = fbcsp.get("permutation_scores")
    if fbcsp_null is not None and len(fbcsp_null) > 0:
        fbcsp_percentile = (100 * np.mean(np.asarray(fbcsp_null) <= fbcsp["balanced_accuracy"]))
    else:
        fbcsp_percentile = np.nan
    return {
        # Required columns: original names
        "Participant": participant,
        "N_Permutations_Completed": results["n_permutations_completed"],
        "Accuracy_RG": rg["accuracy"],
        "Kappa_RG": rg["kappa"],
        "Precision_RG": rg["precision"],
        "Recall_RG": rg["recall"],
        "Specificity_RG": rg["specificity"],
        "P_value_RG": rg.get("p_value", np.nan),
        "Accuracy_FBCSP": fbcsp["accuracy"],
        "Kappa_FBCSP": fbcsp["kappa"],
        "Precision_FBCSP": fbcsp["precision"],
        "Recall_FBCSP": fbcsp["recall"],
        "Specificity_FBCSP": fbcsp["specificity"],
        "P_value_FBCSP": fbcsp.get("p_value", np.nan),
        "Percentile_FBCSP": fbcsp_percentile,
        "Best_CSP_components": best_csp,
        # Additional metrics
        "Balanced_Accuracy_RG": rg["balanced_accuracy"],
        "Dev_CV_Mean_Balanced_Accuracy_RG": rg["dev_cv_mean_bacc"],
        "Dev_CV_Repeat_SD_Balanced_Accuracy_RG": rg["dev_cv_repeat_sd_bacc"],

        "Balanced_Accuracy_FBCSP": fbcsp["balanced_accuracy"],
        "Dev_CV_Mean_Balanced_Accuracy_FBCSP": fbcsp["dev_cv_mean_bacc"],
        "Dev_CV_Repeat_SD_Balanced_Accuracy_FBCSP": fbcsp["dev_cv_repeat_sd_bacc"],

        "N_Heldout_Trials": int(np.unique(rg_trial_ids).size),
        "N_Test_Windows": int(rg_trial_ids.size),
        "TN_RG": int(rg_tn),
        "FP_RG": int(rg_fp),
        "FN_RG": int(rg_fn),
        "TP_RG": int(rg_tp),
        "TN_FBCSP": int(fb_tn),
        "FP_FBCSP": int(fb_fp),
        "FN_FBCSP": int(fb_fn),
        "TP_FBCSP": int(fb_tp),
        "Best_RG_parameters_all_folds": str(rg["cv_fold_parameters"]),
        "Best_CSP_components_all_folds": str(fbcsp["cv_fold_parameters"]),
        "Best_RG_shrinkage": rg["best_parameter"],
    }

####################################################################################### main execution #####################################################################
# settings

# "all"    -> all uncompleted participants
# "only"   -> one specific participant file
# "from"   -> start from a selected file
# "failed" -> retry files in the error log

RUN_MODE = "all"
TARGET_FILE = "P01_ProtocolI"
FORCE_REPROCESS = True
# Reuse existing INPUT_FOLDER
RESULTS_FOLDER = INPUT_FOLDER / "window_level_5x10_trial_summary"
CSV_COLUMNS = REQUIRED_COLUMNS + EXTRA_COLUMNS

PROTOCOLS = ("ProtocolI", "ProtocolII")
GROUP_TYPES = ("independent", "matched")


# ==========================================
# CSV HELPERS - NUMPY ONLY
# ==========================================

def get_result_path(protocol, group_type):
    filename = (
        f"All_Participants_Results_"
        f"{protocol}_{group_type}.csv"
    )
    return RESULTS_FOLDER / filename


def read_csv_rows(path):
    if not path.exists() or path.stat().st_size == 0:
        return []

    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    return rows


def participant_completed(
    participant, protocol, group_type
):
    path = get_result_path(protocol, group_type)
    rows = read_csv_rows(path)

    for row in rows:
        if str(row.get("Participant")) != participant:
            continue

        try:
            scores_present = all(
                np.isfinite(float(row[f"Accuracy_{method}"]))
                for method in ("RG", "FBCSP")
            )
            completed = int(row.get("N_Permutations_Completed") or 0)

            if not scores_present or completed != N_PERMUTATIONS:
                return False

            if N_PERMUTATIONS == 0:
                return True

            return all(
                np.isfinite(float(row[f"P_value_{method}"]))
                for method in ("RG", "FBCSP")
            )
        except (KeyError, TypeError, ValueError):
            return False
        
def save_csv_rows(rows, path, columns):

    # Temporary file
    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    # Convert results into a NumPy array
    matrix = np.asarray([
        [
            "" if row.get(col) is None
            else str(row.get(col, ""))
            for col in columns
        ]
        for row in rows
    ], dtype=str)

    if matrix.size == 0:
        matrix = np.empty(
            (0, len(columns)), dtype=str
        )

    # Write CSV
    with open(
        temporary_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        # Column headers
        writer.writerow(columns)

        # Participant results
        writer.writerows(matrix.tolist())

        f.flush()
        os.fsync(f.fileno())

    # Replace original CSV only after successful writing
    os.replace(temporary_path, path)


def save_participant_results(
    participant,
    protocol,
    group_type,
    classifier_results,
):
    path = get_result_path(protocol, group_type)

    rows = read_csv_rows(path)

    # Existing helper from previous code.
    new_row = extract_metrics_row(
        participant, protocol, group_type, classifier_results
    )

    # Replace an existing participant entry.
    rows = [
        row for row in rows
        if str(row.get("Participant")) != participant
    ]

    rows.append(new_row)

    rows.sort(
        key=lambda row: str(row["Participant"])
    )

    save_csv_rows(rows, path, CSV_COLUMNS)
    logger.info(
        "Saved %s | %s | %s | %d participant rows | %s",
        participant, protocol, group_type, len(rows), path.resolve(),
    )

# ==========================================
# MAIN EXECUTION
# ==========================================

RESULTS_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)

participant_groups = {
    **{p: "matched" for p in MATCHED_PARTICIPANTS},
    **{p: "independent" for p in INDEPENDENT_PARTICIPANTS},
}

xdf_files = sorted(INPUT_FOLDER.glob("*.xdf"))

# logger.info(f"Found {len(xdf_files)} XDF files")

# Initialize four files without overwriting existing data.
for protocol in PROTOCOLS:
    for group_type in GROUP_TYPES:
        path = get_result_path(protocol, group_type)

        if not path.exists():
            save_csv_rows([], path, CSV_COLUMNS)


# ==========================================
# SELECT FILES
# ==========================================

if RUN_MODE == "only":

    xdf_files = [
        file for file in xdf_files
        if file.stem.lower() == TARGET_FILE.lower()
    ]

    if not xdf_files:
        raise FileNotFoundError(TARGET_FILE)

elif RUN_MODE == "from":

    matching = [
        i for i, file in enumerate(xdf_files)
        if file.stem.lower() == TARGET_FILE.lower()
    ]

    if not matching:
        raise FileNotFoundError(TARGET_FILE)

    xdf_files = xdf_files[matching[0]:]
elif RUN_MODE != "all":
    raise ValueError("Invalid RUN_MODE")


# ==========================================
# PROCESS FILES
# ==========================================

for filepath in xdf_files:

    match = re.fullmatch(
        r"(P\d{2})_(ProtocolI|ProtocolII)",
        filepath.stem,
        re.IGNORECASE,
    )

    if not match:
        logger.warning(
            f"Skipping: {filepath.name}"
        )
        continue

    participant = match.group(1).upper()

    protocol = (
        "ProtocolI"
        if match.group(2).lower() == "protocoli"
        else "ProtocolII"
    )

    group_type = participant_groups.get(participant)

    if group_type is None:
        logger.warning(
            f"Unknown participant: {participant}"
        )
        continue

    # Skip previously completed participants.
    if not FORCE_REPROCESS:
        if participant_completed(
            participant, protocol, group_type
        ):
            # logger.info(
            #     f"Already completed: {filepath.name}"
            # )
            continue

    try:
        # logger.info(
        #     f"Processing: {filepath.name}"
        # )

        participant_result = process_participant(
            filepath=filepath,
            protocol=protocol,
            group_type=group_type,
        )

        classifier_results = participant_result

        # Immediately save result to correct CSV.
        save_participant_results(
            participant,
            protocol,
            group_type,
            classifier_results,
        )


    except Exception:
        logger.exception("Failed processing %s | protocol=%s", filepath.name, protocol)
        if RUN_MODE == "only":
            raise
        continue
