"""Command line entry point for the standalone ensemble workflow."""

import argparse
import sys
from .workflow import Options, run


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="pyconsolv-ensemble",
        description="Search a neutral organic molecule and optionally refine its conformers.",
    )
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--smiles")
    inp.add_argument("--sdf", help="One 3D molecule")
    p.add_argument("--output", required=True, help="New directory, or an identical run to resume")
    p.add_argument(
        "--proposals-sdf",
        help="Stream of externally generated 3D structures in the same explicit-H atom order",
    )
    p.add_argument("--seed", type=int, default=41)
    p.add_argument(
        "--attempts", type=int, default=100, help="Total MMFF attempts, including initialization"
    )
    p.add_argument(
        "--policy",
        choices=[
            "energy",
            "uniform",
            "etkdg",
            "flow",
            "mixture",
            "shuffled",
            "harmonic",
            "marginal",
            "resample",
        ],
        default="energy",
    )
    p.add_argument(
        "--embed-fraction",
        type=float,
        help="Independent embedding fraction (default 0.3 for rings, 0 otherwise)",
    )
    p.add_argument(
        "--rmsd", type=float, default=0.25, help="Symmetry-aware RMSD threshold in angstroms"
    )
    p.add_argument("--merge-mirrors", action="store_true")
    p.add_argument(
        "--adaptive", action="store_true", help="Update proxy promotion after each batch"
    )
    p.add_argument("--refine", choices=["none", "gfn2", "gxtb", "mace"], default="none")
    p.add_argument("--solvent", choices=["gas", "water", "chloroform"], default="gas")
    p.add_argument("--limit", type=int, default=20, help="MMFF classes to refine, 0 for all")
    p.add_argument(
        "--diversity", type=float, default=0.2, help="Fraction of slots reserved for diversity"
    )
    p.add_argument(
        "--rescue",
        type=int,
        default=0,
        help="Additional raw proposals for first refinement, within cap for direct DFT",
    )
    p.add_argument("--dft", type=int, default=0, help="Maximum ORCA r2SCAN-3c jobs, 0 to disable")
    p.add_argument(
        "--frequencies",
        action="store_true",
        help="Require positive vibrational frequencies for xTB",
    )
    p.add_argument(
        "--direct-grid",
        type=int,
        default=0,
        help="Up to this many additional raw staggered starts at GFN2 (does not change DFT cap)",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--retries", type=int, default=0, help="Retry process failures in a fresh directory"
    )
    p.add_argument(
        "--dft-start",
        choices=["source", "refined"],
        default="refined",
        help="Start ORCA from the source or relaxed proxy geometry",
    )
    p.add_argument(
        "--timeout", type=int, default=3600, help="Timeout in seconds per external optimizer"
    )
    p.add_argument("--xtb", default="xtb")
    p.add_argument("--gxtb", default="gxtb", help="Path to the xTB build with --gxtb support")
    p.add_argument("--orca", default="orca")
    p.add_argument("--mace-python")
    p.add_argument("--mace-model", help="Trusted local MACE-OFF23 weights")
    args = vars(p.parse_args(argv))
    output = args.pop("output")
    try:
        options = Options(**args)
        if options.dft:
            print(
                f"ORCA job cap: {options.dft}, including frequencies. Retries per job: {options.retries}.",
                flush=True,
            )
        summary = run(output, options)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f"{exc}\n")
    for stage in summary["stages"]:
        print(
            f"{stage['method']} ({stage['solvent']})  {stage['distinct']} distinct, "
            f"{stage['accepted']}/{stage['attempts']} valid"
        )
    print(f"{output}/{summary['final_sdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
