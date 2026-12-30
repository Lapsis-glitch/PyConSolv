"""Command line entry point for the standalone ensemble workflow."""

import argparse
from concurrent.futures.process import BrokenProcessPool
import signal
import sys
from .backends import SOLVENTS
from .complexes import LONGER, described, load_complex
from .workflow import Options, run


def _terminate(signum, frame):
    """Turn a termination request into an exception, so that running optimizers are stopped."""
    raise SystemExit(128 + signum)


def _other_compounds(stage):
    """Sentence about the optimizations that did not end in a conformer of the input."""
    kinds = stage["changed"]
    count, lowest = (f(k[key] for k in kinds.values()) for f, key in ((sum, "count"), (min, "relative_kcal_mol")))
    names = ", ".join(f"{name} {kind['count']}" for name, kind in kinds.items())
    side = "above" if lowest >= 0 else "below"
    return (
        f"{count} of {stage['optimizations']} optimizations ended in another compound ({names}). The lowest "
        f"of these is {abs(lowest):.1f} kcal/mol {side} the best conformer, see changed.xyz"
    )


def _dropped(stage):
    """Sentence about the structures that were optimized with DFT without a result that counts."""
    names = []
    for f in stage["failures"]:
        name = f["id"] + (" (the input)" if f.get("input") else "")
        above = f.get("relative_kcal_mol")
        if above is None:
            names.append(f"{name} failed ({f['reason']})")
        else:
            side = "above" if above >= 0 else "below"
            names.append(
                f"{name} ended in another compound ({f['reason']}), {abs(above):.1f} kcal/mol {side} the "
                "lowest conformer"
            )
    return f"{len(names)} of {stage['attempts']} structures dropped: {'. '.join(names)}"


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="pyconsolv-ensemble",
        description="Search the conformers of a neutral organic molecule or a metal complex.",
    )
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--smiles")
    inp.add_argument("--sdf", help="One 3D molecule")
    inp.add_argument("--xyz", help="One closed-shell metal complex, for --explore")
    p.add_argument("--charge", type=int, default=0, help="Total charge of the complex")
    p.add_argument(
        "--no-new-bonds",
        dest="new_bonds",
        action="store_false",
        help="Drop structures in which a free donor atom or a C-H bond of --xyz has bound to a metal",
    )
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
        help="Independent embedding fraction (default: share of flexible rings in the freedom)",
    )
    p.add_argument(
        "--rmsd", type=float, default=0.25, help="Symmetry-aware RMSD threshold in angstroms"
    )
    p.add_argument(
        "--merge-mirrors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Count a conformer and its mirror image as one, unless the molecule is chiral",
    )
    p.add_argument(
        "--adaptive", action="store_true", help="Update proxy promotion after each batch"
    )
    p.add_argument("--refine", choices=["none", "gfn2", "gxtb", "mace"], default="none")
    p.add_argument("--solvent", choices=["gas", *SOLVENTS], default="gas")
    p.add_argument(
        "--explore",
        type=int,
        default=0,
        metavar="CALLS",
        help="Search directly on the --refine surface with up to this many xTB evaluations",
    )
    p.add_argument(
        "--window",
        type=float,
        default=3.0,
        help="Energy window of interest for --explore in kcal/mol",
    )
    p.add_argument(
        "--limit",
        type=int,
        help="Classes to refine, 0 for all (default 20, or all with --explore --frequencies)",
    )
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
    p.add_argument("--dft-cores", type=int, default=1, help="Cores for each ORCA job (default 1)")
    p.add_argument(
        "--no-dft-frequencies",
        dest="dft_frequencies",
        action="store_false",
        help="Skip the check of ORCA minima with frequencies, which takes days for large molecules",
    )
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
    p.add_argument(
        "--explicit",
        type=float,
        default=0.0,
        metavar="NS",
        help="Weigh the final conformers by a simulation of this length in explicit --solvent",
    )
    p.add_argument(
        "--topology",
        metavar="PRMTOP",
        help="AMBER topology of the complex without solvent, for --explicit with --xyz",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=10000,
        help="Largest number of frames that --explicit optimizes, 0 for none",
    )
    p.add_argument(
        "--groups",
        type=int,
        default=3,
        help="Independent groups of nine tempered copies for --explicit",
    )
    p.add_argument("--platform", default="auto", help="OpenMM platform for --explicit")
    p.add_argument("--openmm-python", help="Interpreter with OpenMM, if it is not this one")
    args = vars(p.parse_args(argv))
    output = args.pop("output")
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        options = Options(**args)
        if options.dft:
            kind = "including" if options.dft_frequencies else "without"
            print(
                f"ORCA job cap: {options.dft}, {kind} frequencies. Retries per job: {options.retries}.",
                flush=True,
            )
        if options.xyz:
            print(described(load_complex(options.xyz, options.charge)), flush=True)
        summary = run(output, options)
    except BrokenProcessPool:
        text = "A worker was killed, probably because the memory ran out."
        p.exit(1, f"{text} Repeat the command with fewer --workers to continue the run.\n")
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f"{exc}\n")
    finally:
        signal.signal(signal.SIGTERM, previous)
    for stage in summary["stages"]:
        if stage["method"] == "explicit":
            print(stage["text"])
            continue
        text = f"{stage['method']} ({stage['solvent']})  {stage['distinct']} distinct, "
        if "found_in_second_half" in stage:
            late = stage["found_in_second_half"]
            text += f"{100 * late:.0f}% of them only found in the second half"
            text += ". A larger --explore would find more" if late > 0.05 else ""
        else:
            text += f"{stage['accepted']}/{stage['attempts']} valid"
        print(text)
        if stage["method"] == "orca" and stage["failures"]:
            print(_dropped(stage))
        if stage.get("input_problem"):
            print(f"Warning: the input itself has no minimum with this method ({stage['input_problem']})")
        above, name = stage.get("input_relative_kcal_mol", 0), stage.get("input_conformer")
        if name and stage["input_only"] and stage["distinct"] == 1:
            print(f"Only the input ({name}) is left, so nothing can be said about the ranking of the search")
        elif name and stage["input_only"] and name == stage["representatives"][0]:
            print(
                f"The input ({name}) is lower than all conformers from the search with this method. The search "
                "therefore ranks this complex wrongly and can have missed better conformers, too"
            )
        elif name:
            same = "The input" if stage["input_only"] else "The input becomes the same conformer as another structure. It"
            print(f"{same} ({name}) is {above:.1f} kcal/mol above the lowest conformer")
        elif above > 3:
            check = "" if any(s["method"] == "orca" for s in summary["stages"]) else ". Compare both with DFT"
            print(
                f"The input relaxes to a structure {above:.1f} kcal/mol above the lowest conformer. Either it is "
                f"not the best conformer, or this method ranks the conformers wrongly{check}"
            )
        if stage.get("changed"):
            print(_other_compounds(stage))
        if stage.get("lost", {}).get("new_bond"):
            print(
                f"{stage['lost']['new_bond']} of {stage['optimizations']} optimizations were dropped "
                "because a free donor atom or a C-H bond had bound to a metal"
            )
        if stage.get("also_bound"):
            check = ". Check with DFT whether they are real. --no-new-bonds leaves such structures out"
            check = "" if stage["method"] == "orca" else check
            print(
                f"In {stage['also_bound']} of {stage['distinct']} conformers, a free donor atom or a C-H "
                f"bond has bound to a metal. {stage['method']}.xyz names these bonds{check}"
            )
        if stage.get("stretched"):
            check = "" if stage["method"] == "orca" else ". Check with DFT whether this is real"
            print(
                f"In {stage['stretched']} of {stage['distinct']} conformers, a bond to a metal is more than "
                f"{LONGER} angstrom longer than in the input. {stage['method']}.xyz names these bonds{check}"
            )
    print(f"{output}/{summary['final_sdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
