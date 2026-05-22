#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

script_dir = Path(__file__).parent

parser = argparse.ArgumentParser(description="Launch fairseq_ft.sbatch for checkpoints that lack a -ft output directory.")
parser.add_argument("search_dir", nargs="?", type=Path, default=Path("."), help="Directory to search (default: current directory)")
parser.add_argument("--finetune-script", type=Path, default=Path("./fairseq_ft.sbatch"), metavar="PATH", help="Path to fairseq_ft.sbatch (default: ./fairseq_ft.sbatch)")
parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts and launch all jobs automatically")
args = parser.parse_args()

search_dir = args.search_dir
finetune_script = args.finetune_script

if not finetune_script.is_file():
    parser.error(f"fairseq_ft.sbatch not found at {finetune_script}")

launched = 0
skipped = 0

for checkpoint in sorted(search_dir.glob("*-cpt/checkpoint_best.pt")):
    name = checkpoint.parent.name.removesuffix("-cpt")
    ft_dir = search_dir / f"{name}-ft"

    if (ft_dir / "checkpoint_best.pt").is_file():
        print(f"Skipping {name} — {name}-ft already exists")
        skipped += 1
    else:
        if not args.yes:
            answer = input(f"Launch finetune for {name}? [y/N] ").strip().lower()
            if answer != "y":
                print(f"Skipping {name}")
                skipped += 1
                continue
        print(f"Launching finetune for {name}")
        subprocess.run(["sbatch", str(finetune_script), search_dir.name, name], check=True)
        launched += 1

print(f"\nDone: {launched} launched, {skipped} skipped.")
