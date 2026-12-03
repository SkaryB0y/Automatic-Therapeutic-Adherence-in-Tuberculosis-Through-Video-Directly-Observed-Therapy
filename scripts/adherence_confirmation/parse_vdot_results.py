"""
scripts/adherence_confirmation/parse_vdot_results.py

Parses a run_pipeline.py batch log (one "===VIDEO=== <patient>/<clip> file=<name>"
marker per clip, followed by that clip's printed JSON result) and merges it
with the session_metadata.xlsx ground truth into one flat CSV — the data
source for notebooks/adherence_confirmation/pipeline/vdot_v7_results_analysis.ipynb.

No openpyxl dependency: .xlsx is a zip of XML sheets, parsed directly with
stdlib zipfile + xml.etree (mirroring how docx text was extracted earlier
this session) rather than installing a new package into a venv already known
to have a fragile numpy/torch pairing.

Input dataset (videos, photos, metadata) lives under data/; run output (this
script's CSV, raw batch logs, calibration scores) lives under experiments/ —
same split used by every other module in this repo.

Usage:
    python scripts/adherence_confirmation/parse_vdot_results.py \\
        --log experiments/adherence_confirmation/vdot_v7/raw_batch_log.log \\
        --metadata data/adherence_confirmation/vdot_v7/session_metadata.xlsx \\
        --output experiments/adherence_confirmation/vdot_v7/results_summary.csv
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col_to_idx(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheet(path: str | Path, sheet_file: str = "xl/worksheets/sheet1.xml") -> pd.DataFrame:
    """Read one worksheet of an .xlsx file into a DataFrame (first row = header),
    without requiring openpyxl."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(NS + "si"):
                texts = [t.text or "" for t in si.iter(NS + "t")]
                shared.append("".join(texts))

        root = ET.fromstring(z.read(sheet_file))
        rows = []
        max_col = 0
        for row in root.iter(NS + "row"):
            row_data = {}
            for c in row.findall(NS + "c"):
                idx = _col_to_idx(c.get("r"))
                max_col = max(max_col, idx)
                t = c.get("t")
                v_el = c.find(NS + "v")
                if v_el is None:
                    val = ""
                elif t == "s":
                    val = shared[int(v_el.text)]
                else:
                    val = v_el.text
                row_data[idx] = val
            rows.append(row_data)

    header = [rows[0].get(i, "") for i in range(max_col + 1)]
    data = [[r.get(i, "") for i in range(max_col + 1)] for r in rows[1:]]
    return pd.DataFrame(data, columns=header)


def parse_log(log_path: str | Path) -> pd.DataFrame:
    """Extract one row per clip from a run_pipeline.py batch log."""
    with open(log_path, encoding="utf-8", errors="replace") as f:
        content = f.read()

    # Each clip's block: "===VIDEO=== <patient>/<clip> file=<name>" ... up to
    # the next "===VIDEO===" or "===ALL_DONE===" marker.
    blocks = re.split(r"===VIDEO=== (\S+)/(\S+) file=(\S+)\n", content)

    rows = []
    for i in range(1, len(blocks), 4):
        patient_id, clip_code, file_name, body = blocks[i], blocks[i + 1], blocks[i + 2], blocks[i + 3]

        row = {
            "patient_id": patient_id,
            "clip_code": clip_code,
            "recording_id": file_name,
            "pipeline_status": "ok",
            "error": "",
        }

        if "Traceback" in body:
            row["pipeline_status"] = "crashed"
            row["error"] = body.strip().splitlines()[-1] if body.strip() else "unknown"
            rows.append(row)
            continue

        # No leading \n required before the JSON: run_pipeline.py's own CLI
        # output has one (from its "\nVideo: ...\n" print before the JSON
        # dump), but run_pipeline_batch.py's per-clip loop prints the JSON
        # right after the "===VIDEO===" marker with nothing in between.
        json_match = re.search(r"(\{.*\})\n\nADHERENCE CONFIRMED: (\w+)", body, re.S)
        if not json_match:
            row["pipeline_status"] = "incomplete"
            row["error"] = "no JSON result found (run may still be in progress)"
            rows.append(row)
            continue

        try:
            result = json.loads(json_match.group(1))
        except json.JSONDecodeError as exc:
            row["pipeline_status"] = "parse_error"
            row["error"] = str(exc)
            rows.append(row)
            continue

        identity = result.get("identity", {})
        medication = result.get("medication", {})
        ingestion = result.get("ingestion", {})

        row.update({
            "identity_checked": identity.get("checked"),
            "identity_match": identity.get("match"),
            "identity_patient_id": identity.get("patient_id"),
            "identity_score": identity.get("score"),
            "medication_checked": medication.get("checked"),
            "medication_match": medication.get("match"),
            "medication_score": medication.get("score"),
            "medication_label": medication.get("label"),
            "ingestion_status": ingestion.get("status"),
            "ingestion_detected": ingestion.get("ingestion_detected"),
            "intake_prob": ingestion.get("intake_prob"),
            "adherence_confirmed": result.get("adherence_confirmed"),
            # Optional — only present in run_pipeline_thirds_experiment.py's output.
            "total_frames": result.get("total_frames"),
            "thirds": result.get("thirds"),
        })
        rows.append(row)

    # Keep the latest occurrence per clip — a clip may appear more than once
    # if a failed run was retried by appending a second log to the first.
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset=["recording_id"], keep="last")


def main() -> None:
    p = argparse.ArgumentParser("Merge a run_pipeline.py batch log with session metadata ground truth")
    p.add_argument("--log", type=str, required=True)
    p.add_argument("--metadata", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    args = p.parse_args()

    results_df = parse_log(args.log)
    meta_df = read_xlsx_sheet(args.metadata)

    merged = meta_df.merge(
        results_df, left_on="Recording ID", right_on="recording_id", how="left",
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    n_total = len(meta_df)
    n_done = merged["pipeline_status"].eq("ok").sum()
    n_crashed = merged["pipeline_status"].eq("crashed").sum()
    n_pending = merged["recording_id"].isna().sum()
    print(f"Metadata rows:     {n_total}")
    print(f"Completed clips:   {n_done}")
    print(f"Crashed clips:     {n_crashed}")
    print(f"Not yet run:       {n_pending}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
