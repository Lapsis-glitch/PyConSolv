"""Restrained preparation and independent trajectories of a parameterized periodic box."""

import json
from pathlib import Path
import numpy as np
from PyConSolv.ensemble.workflow import _atomic, _checkpoint, _checksum, _lock
from PyConSolv.ensemble.backends import digest


def swarm(
    output,
    system_xml,
    positions_nm,
    solute,
    *,
    seed=701,
    replicas=2,
    temperature=298.15,
    release=500,
    equilibration=1000,
    blocks=10,
    stride=100,
    platform="CPU",
):
    """Run 1 fs Langevin NVT from an already packed, mapped solute and environment.

    positions_nm is the whole box in OpenMM particle order. Provide a separate packed box
    for each starting conformer. Only completed replicas are reusable after interruption.
    """
    import openmm as mm
    from openmm import unit

    if any(
        type(k) != int or k < 1 for k in (seed, replicas, release, equilibration, blocks, stride)
    ):
        raise ValueError("Positive integer seed and step counts required")
    if seed + 2 * replicas >= 2**31 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature or seed out of range")
    system = mm.XmlSerializer.deserialize(Path(system_xml).read_text())
    n = system.getNumParticles()
    x = np.asarray(positions_nm, float)
    if x.shape != (n, 3) or not np.isfinite(x).all() or not system.usesPeriodicBoundaryConditions():
        raise ValueError("Provide a periodic full system and finite coordinates in nm")
    if (
        not 0 < len(solute) < n
        or len(set(solute)) != len(solute)
        or any(type(i) != int or i < 0 or i >= n or system.isVirtualSite(i) for i in solute)
    ):
        raise ValueError("Invalid solute indices")
    if any(
        isinstance(f, mm.MonteCarloBarostat) or "Barostat" in type(f).__name__
        for f in system.getForces()
    ):
        raise ValueError("Supply a fixed-volume system without a barostat")
    restraint = mm.CustomExternalForce("0.5*pcs_k*periodicdistance(x,y,z,x0,y0,z0)^2")
    restraint.addGlobalParameter("pcs_k", 1000.0)
    for key in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(key)
    for i in solute:
        restraint.addParticle(i, x[i])
    system.addForce(restraint)
    settings = dict(
        system=digest(system_xml),
        coordinates=_checksum(x.tolist()),
        solute=list(solute),
        seed=seed,
        temperature=temperature,
        platform=platform,
        release=release,
        equilibration=equilibration,
        blocks=blocks,
        stride=stride,
        version=mm.__version__,
        code=digest(__file__),
    )
    root = Path(output).resolve()
    masses = [system.getParticleMass(i)._value for i in range(n)]
    freedom = 3 * sum(m > 0 for m in masses) - system.getNumConstraints()
    freedom -= 3 * any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())

    def simulate(index):
        integrator = mm.LangevinMiddleIntegrator(temperature, 1.0, 0.001)
        integrator.setRandomNumberSeed(seed + 2 * index)
        props = {"Threads": "1"} if platform == "CPU" else {}
        ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform), props)
        ctx.setPositions(x)
        ctx.computeVirtualSites()
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 1000)
        ctx.setVelocitiesToTemperature(temperature, seed + 2 * index + 1)
        # A minimized box takes up half of the kinetic energy. Strong friction replaces it in time.
        integrator.setFriction(10.0)
        for k in (1000.0, 100.0, 10.0):
            ctx.setParameter("pcs_k", k)
            integrator.step(release)
        ctx.setParameter("pcs_k", 0.0)
        integrator.step(equilibration)
        integrator.setFriction(1.0)
        frames = []
        for _ in range(blocks):
            integrator.step(stride)
            state = ctx.getState(getPositions=True, getEnergy=True)
            xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            if not np.isfinite(energy) or not np.isfinite(xyz).all():
                raise mm.OpenMMException("nonfinite energy or coordinates")
            kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            frames.append(
                dict(
                    solute_nm=xyz[list(solute)].tolist(),
                    potential_kj_mol=energy,
                    temperature_k=2 * kinetic / (freedom * 8.31446261815324e-3),
                )
            )
        return dict(frames=frames, production_ps=blocks * stride / 1000, seed=seed + 2 * index)

    def attempt(index):
        """One unstable replica must not discard the others."""
        try:
            return simulate(index)
        except mm.OpenMMException as e:
            return dict(error=f"Unstable trajectory: {e}", seed=seed + 2 * index)

    with _lock(root):
        path = root / "swarm.json"
        if path.exists():
            if json.loads(path.read_text()) != settings:
                raise ValueError("Changed inputs")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Use an empty directory")
        _atomic(path, settings)
        (root / "records").mkdir(exist_ok=True)
        return [
            _checkpoint(
                root, f"replica-{i:06}", dict(settings=_checksum(settings)), lambda: attempt(i)
            )
            for i in range(replicas)
        ]
