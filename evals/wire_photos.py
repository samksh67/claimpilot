"""Copy photographs from the Coco Car Damage Detection dataset into `data/photos/`.

The eval claims are synthetic, so their photographs have to come from somewhere. This maps
ten images from the Kaggle set onto the ten eval claims whose narratives they actually fit,
and copies them to the paths `evals/dataset.json` already names.

`data/photos/` is gitignored — the images are not ours to redistribute — so this script is
how the mapping survives in the repo. Run it once after downloading the dataset::

    python evals/wire_photos.py                          # from ~/Downloads/archive
    python evals/wire_photos.py --archive /path/to/set
    python evals/wire_photos.py --check                  # report, copy nothing

**Every claim keeps its written captions.** A caption is the stand-in the damage agent
falls back to when an image file is absent, which is what keeps a fresh checkout runnable
without a Kaggle account. Wiring a photograph in replaces the *first* photograph of a claim
only; the remaining slots stay captions, so those claims assess on
`photos_partial` rather than `photos`.

**Why only ten, and only these ten.** The Kaggle set annotates five parts — front bumper,
rear bumper, door, hood, headlamp — so it can only serve claims whose damage is collision
damage to a body panel. It has no hail, no glass, no flood, no bent wheels, and no
catalytic converters, which is most of the rest of the eval set. Claims whose severity
turns on evidence a single photograph cannot carry (CP-EVAL-006's deployed airbags,
CP-EVAL-018's water line, CP-EVAL-027's kinked frame rail) are deliberately left on
captions rather than given an image that would understate them.

Photographs were chosen by looking at them, not by their labels: each one had to match the
claim's narrative in area, mechanism, and rough severity, so that attaching it does not
quietly invalidate the ground truth the claim was labelled with.

One was wired and then withdrawn, which is the standard worth holding to. CP-EVAL-017
describes keying down four panels; the closest image in the set shows scratches across two,
and the agent duly read it a severity band lighter than the claim is labelled. The
photograph was not wrong and neither was the agent — the image simply does not depict that
loss, and leaving it in would have made the claim score as a permanent miss for a reason
that has nothing to do with the agent. A photograph that does not fit the claim is worse
than no photograph, because a caption at least describes the loss the label was written
for.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:  # allow `python evals/wire_photos.py` from anywhere
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_ARCHIVE = Path.home() / "Downloads" / "archive"

# claim id -> (source image inside the archive, destination under data/photos/, why it fits)
MAPPING: dict[str, tuple[str, str, str]] = {
    "CP-EVAL-001": (
        "val/1.jpg",
        "CP-EVAL-001/rear_bumper_01.jpg",
        "rear bumper corner creased and scuffed — the rear-end collision claim",
    ),
    "CP-EVAL-004": (
        "train/6.jpg",
        "CP-EVAL-004/damage_01.jpg",
        "FRONT bumper damage, which is the point: the claimant reports being rear-ended",
    ),
    "CP-EVAL-010": (
        "train/43.jpg",
        "CP-EVAL-010/front_01.jpg",
        "front bumper torn open with the headlight assembly destroyed — the deer strike",
    ),
    "CP-EVAL-014": (
        "train/63.jpg",
        "CP-EVAL-014/rear_01.jpg",
        "rear bumper folded at the corner with the lamp housing disturbed — the pole reverse",
    ),
    "CP-EVAL-016": (
        "train/4.jpg",
        "CP-EVAL-016/front_01.jpg",
        "front bumper and fender pushed rearward — the unlisted driver's rear-ending",
    ),
    "CP-EVAL-019": (
        "train/17.jpg",
        "CP-EVAL-019/driver_door_01.jpg",
        "both doors creased with paint transfer — the airport car park hit",
    ),
    "CP-EVAL-020": (
        "train/40.jpg",
        "CP-EVAL-020/fender_01.jpg",
        "heavy rust along the broken paint edge — this claim's pre-existing-damage signal",
    ),
    "CP-EVAL-023": (
        "train/16.jpg",
        "CP-EVAL-023/door_ding_01.jpg",
        "a light door scuff and shallow crease — the below-deductible door ding",
    ),
    "CP-EVAL-024": (
        "train/41.jpg",
        "CP-EVAL-024/front_01.jpg",
        "front corner torn open with the wheel and tyre untouched — the track-day contact",
    ),
}


def wire(archive: Path, *, check_only: bool = False) -> int:
    """Copy every mapped photograph into `data/photos/`.

    Args:
        archive: The unzipped Kaggle dataset directory.
        check_only: Report what would happen without copying anything.

    Returns:
        A process exit code: 0 when every photograph is in place, 1 otherwise.
    """
    photos_dir = ROOT_DIR / "data" / "photos"
    missing: list[str] = []

    for claim_id, (source, destination, why) in MAPPING.items():
        source_path = archive / source
        destination_path = photos_dir / destination

        if not source_path.is_file():
            missing.append(f"{claim_id}: {source_path} not found")
            print(f"  MISSING  {claim_id:<14} {source}")
            continue

        if check_only:
            state = "present" if destination_path.is_file() else "would copy"
            print(f"  {state:<9}{claim_id:<14} {source:<12} -> {destination}")
            continue

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
        size_kb = destination_path.stat().st_size // 1024
        print(f"  copied   {claim_id:<14} {source:<12} -> {destination} ({size_kb} KB)")
        print(f"           {why}")

    if missing:
        print(f"\n{len(missing)} photograph(s) could not be found:")
        for problem in missing:
            print(f"  {problem}")
        print(
            "\nPoint --archive at the unzipped Coco Car Damage Detection directory (the one "
            "holding img/, train/, test/, val/)."
        )
        return 1

    print(f"\n{len(MAPPING)} photograph(s) wired into data/photos/.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Copy the mapped photographs, or report on them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="The unzipped Kaggle dataset directory.",
    )
    parser.add_argument(
        "--check", action="store_true", help="Report what would be copied, and copy nothing."
    )
    args = parser.parse_args(argv)

    print(f"Coco Car Damage Detection -> data/photos/  (archive: {args.archive})\n")
    return wire(args.archive, check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
