"""Neutral singlet screening fixtures. No assertion about ground state or populations."""

import numpy as np
from PyConSolv.refinement.metal import refine


def example(symbol):
    if symbol == "Zn":
        geometry = "tetrahedral"
        directions = np.array([[1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]]) / np.sqrt(3)
    else:
        geometry = "square-planar"
        directions = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    poses = []
    for phase in (0, np.pi / 3):
        xyz = [np.zeros(3), *(directions * np.array([2.31, 2.31, 2.08, 2.08])[:, None])]
        for j, u in enumerate(directions[2:]):
            a = np.cross(u, [0, 0, 1])
            a /= np.linalg.norm(a)
            for theta in phase * (1 - j) + np.arange(3) * 2 * np.pi / 3:
                xyz.append(
                    xyz[3 + j]
                    + 1.02
                    * (
                        u / 3
                        + np.sqrt(8) / 3 * (a * np.cos(theta) + np.cross(u, a) * np.sin(theta))
                    )
                )
        poses.append(xyz)
    return dict(
        elements=[symbol, "Cl", "Cl", "N", "N"] + ["H"] * 6,
        poses=poses,
        metal=0,
        donors=[1, 2, 3, 4],
        geometry=geometry,
        charge=0,
        multiplicity=1,
    )


if __name__ == "__main__":
    for element in ("Zn", "Pd", "Pt"):
        for medium in ("gas", "water"):
            rows = refine(f"runs/m7/{element}-{medium}", **example(element), solvent=medium)
            print(element, medium, [r.get("error", r.get("lowest_cm")) for r in rows], flush=True)

    # Separate follow-up with broken starting symmetry. Keep failures in the original panel.
    for element in ("Zn", "Pd", "Pt"):
        for medium in ("gas", "water"):
            case = example(element)
            case["poses"] = np.array(case["poses"]) + np.random.default_rng(8143).normal(
                0, 0.055, (2, 11, 3)
            )
            rows = refine(f"runs/m7/perturbed-{element}-{medium}", **case, solvent=medium)
            print(
                "perturbed",
                element,
                medium,
                [r.get("error", r.get("lowest_cm")) for r in rows],
                flush=True,
            )
