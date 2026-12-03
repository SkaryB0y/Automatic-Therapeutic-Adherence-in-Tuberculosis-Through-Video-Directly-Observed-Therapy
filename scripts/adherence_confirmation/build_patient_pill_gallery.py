"""
scripts/adherence_confirmation/build_patient_pill_gallery.py

Build a per-patient pill retrieval gallery CSV — either scoped to real NDC
codes a patient is prescribed (filtered from ePillID's master dataset), or
for external/simulated items with no ePillID entry at all (e.g. a TicTac
standing in for a pill during pipeline testing). See
src/adherence_confirmation/enrollment/pill_gallery.py for why this is
separate from the dataset-wide gallery_{1shot,2shot,full}.csv splits.

Intended to run inside mobilenetv4_service's container (image
tese-pill-pytorch) — the winning medication embedder — which already mounts
./src, ./data, ./weights and has pandas + faiss-gpu; no new dependencies
needed for this script (gallery *building* is pure pandas/pathlib, no model
call — the embedder only gets invoked at query time).

Usage — real NDC code(s) already in ePillID:
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/build_patient_pill_gallery.py \\
        --patient_id p001 --ndc 00002-3228 00071-0155

Usage — external/simulated item (e.g. TicTac):
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/build_patient_pill_gallery.py \\
        --patient_id 002 --custom_class_id TICTAC \\
        --custom_images data/medication_classification/classification/ePillID_data/custom_items/tictac/tictac_2.PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path

from adherence_confirmation.enrollment.pill_gallery import (
    build_patient_gallery, build_custom_gallery,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build a per-patient pill retrieval gallery")
    p.add_argument("--patient_id", type=str, required=True)
    p.add_argument("--ndc", type=str, nargs="+", default=None,
                   help="One or more real NDC class_id codes prescribed to this "
                        'patient, e.g. --ndc 00002-3228 00071-0155. Mutually '
                        "exclusive with --custom_class_id/--custom_images.")
    p.add_argument("--custom_class_id", type=str, default=None,
                   help="Class id for an external/simulated item with no ePillID "
                        "NDC entry, e.g. TICTAC. Must be paired with --custom_images.")
    p.add_argument("--custom_images", type=str, nargs="+", default=None,
                   help="Reference image path(s) for --custom_class_id. Must live "
                        "under data/medication_classification/classification/ePillID_data/ "
                        "(the retrieval dataloader resolves image_path relative to that root).")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Defaults to ePillID_data/retrieval/patients/")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    has_ndc    = args.ndc is not None
    has_custom = args.custom_class_id is not None or args.custom_images is not None

    if has_ndc and has_custom:
        raise ValueError(
            "Use either --ndc or --custom_class_id/--custom_images, not both."
        )
    if not has_ndc and not has_custom:
        raise ValueError(
            "Must supply either --ndc (real NDC code(s)) or --custom_class_id + "
            "--custom_images (external/simulated item)."
        )
    if has_custom and (args.custom_class_id is None or args.custom_images is None):
        raise ValueError("--custom_class_id and --custom_images must be supplied together.")

    output_dir = Path(args.output_dir) if args.output_dir else None

    if has_ndc:
        build_patient_gallery(
            patient_id = args.patient_id,
            ndc_codes  = args.ndc,
            output_dir = output_dir,
        )
    else:
        build_custom_gallery(
            patient_id = args.patient_id,
            entries    = [{
                "class_id":    args.custom_class_id,
                "image_paths": args.custom_images,
            }],
            output_dir = output_dir,
        )


if __name__ == "__main__":
    main()
