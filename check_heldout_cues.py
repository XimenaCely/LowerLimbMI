from pathlib import Path
import csv

import numpy as np
import pyxdf

EEG_NAMES = (
    "SourceEEG",
    "SourceData",
    "LiveAmpSN-054211-0207",
    "LiveAmpSN-054208-0183",
)


def check_heldout_cues(xdf_path, windows_csv):
    eeg_streams, _ = pyxdf.load_xdf(
        str(xdf_path),
        dejitter_timestamps=True,
        select_streams=[{"name": name} for name in EEG_NAMES],
    )
    marker_streams, _ = pyxdf.load_xdf(
        str(xdf_path),
        dejitter_timestamps=True,
        select_streams=[{"name": "TaskOutput"}],
    )

    if not eeg_streams or not marker_streams:
        raise ValueError(f"{xdf_path.name}: missing main EEG or TaskOutput stream")

    eeg = eeg_streams[0]
    markers = marker_streams[0]
    print(f"\n{xdf_path.stem} | EEG={eeg['info']['name'][0]} | markers=TaskOutput")

    for stream in (eeg, markers):
        info = stream["info"]
        print(
            f"{xdf_path.stem} | stream={info['name'][0]} | "
            f"id={info.get('stream_id', '?')} | "
            f"nominal={float(info['nominal_srate'][0]):.4f} Hz | "
            f"effective={float(info['effective_srate']):.4f} Hz",
            flush=True,
        )

    eeg_start = float(eeg["time_stamps"][0])
    eeg_sfreq = float(eeg["info"]["effective_srate"])
    marker_times = np.asarray(markers["time_stamps"], dtype=float)
    if marker_times.size == 0:
        raise ValueError(f"{xdf_path.stem}: TaskOutput contains no timestamps")

    # Reproduce the classifier's conversion to samples on the EEG time axis.
    marker_samples = np.rint((marker_times - eeg_start) * eeg_sfreq).astype(int)

    with windows_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows or any(row["recording"] != xdf_path.stem for row in rows):
        raise ValueError(f"Empty or mismatched window CSV: {windows_csv}")

    trials = sorted({
        (int(row["trial_id"]), int(row["cue_sample"]), int(row["true_label"]))
        for row in rows
    })
    if len(trials) != 2 or {label for _, _, label in trials} != {0, 1}:
        raise ValueError(f"{xdf_path.stem}: unexpected held-out trials: {trials}")

    all_passed = True
    for trial_id, cue_sample, label in trials:
        expected = {0: "RELAX", 1: "WALK"}[label]
        indices = np.flatnonzero(marker_samples == cue_sample)
        marker_rows = [list(markers["time_series"][i]) for i in indices]

        # Column index 2 is marker_out in your classifier.
        tokens = [
            str(row[2]).strip()
            for row in marker_rows
            if len(row) > 2
        ]
        cue_tokens = [token for token in tokens if token in {"WALK", "RELAX"}]
        passed = cue_tokens == [expected]
        all_passed = all_passed and passed

        print(
            f"{xdf_path.stem} | trial={trial_id} | sample={cue_sample} | "
            f"expected={expected} | XDF rows={marker_rows} | "
            f"{'PASS' if passed else 'CHECK'}",
            flush=True,
        )

        if not len(indices):
            nearest = int(np.argmin(np.abs(marker_samples - cue_sample)))
            offset = int(marker_samples[nearest] - cue_sample)
            print(
                f"  Nearest marker: offset={offset:+d} EEG samples | "
                f"row={markers['time_series'][nearest]}",
                flush=True,
            )

    return all_passed

if __name__ == "__main__":
    input_folder = Path(r"A:\ARTICLES\Frontiers2026orMDPI2026\GithubFiles")
    RESULTS_FOLDER = input_folder / "window_level_5x10_trial_summary"

    xdf_files = sorted(input_folder.glob("P[0-9][0-9]_Protocol*.xdf"))
    if not xdf_files:
        raise FileNotFoundError(f"No participant XDF recordings found in {input_folder}")

    passed_count = 0
    needs_review = []

    for xdf_path in xdf_files:
        windows_csv = RESULTS_FOLDER / f"{xdf_path.stem}_FBCSP_test_windows.csv"

        if not windows_csv.is_file():
            print(f"{xdf_path.stem} | MISSING | {windows_csv.name}")
            needs_review.append(xdf_path.stem)
            continue

        try:
            passed = check_heldout_cues(xdf_path, windows_csv)
        except Exception as exc:
            print(f"{xdf_path.stem} | ERROR | {type(exc).__name__}: {exc}")
            needs_review.append(xdf_path.stem)
            continue

        if passed:
            passed_count += 1
        else:
            needs_review.append(xdf_path.stem)

    print(f"\nCue audit: {passed_count}/{len(xdf_files)} recordings passed.")
    if needs_review:
        print("Review:", ", ".join(needs_review))