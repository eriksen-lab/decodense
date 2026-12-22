#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
orbitals module
"""

import numpy as np
from pyscf import gto, scf, dft, lo
from pyscf.pbc import dft as pbc_dft
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc import scf as pbc_scf
from typing import Union

from .tools import dim, contract, logger


def assign_rdm1s(
    mol: Union[gto.Mole, pbc_gto.Cell],
    mf: Union[scf.hf.SCF, dft.rks.KohnShamDFT, pbc_scf.hf.RHF, pbc_dft.rks.RKS],
    mo_coeff: tuple[np.ndarray, np.ndarray],
    mo_occ: tuple[np.ndarray, np.ndarray],
    minao: str,
    pop_method: str,
    ndo: bool,
    verbose: int,
) -> list[np.ndarray]:
    """
    this function returns a list of population weights of each spin-orbital on the
    individual atoms
    """
    # dft logical
    dft_calc = isinstance(mf, dft.rks.KohnShamDFT)

    # rhf reference
    if mo_occ[0].size == mo_occ[1].size:
        rhf = np.allclose(mo_coeff[0], mo_coeff[1]) and np.allclose(
            mo_occ[0], mo_occ[1]
        )
    else:
        rhf = False

    if isinstance(mol, pbc_gto.Cell):
        s = mol.pbc_intor("int1e_ovlp_sph")
    else:
        s = mol.intor_symmetric("int1e_ovlp")

    # molecular dimensions
    alpha, beta = dim(mo_occ)

    # mol object projected into minao basis
    if pop_method == "iao":
        # ndo assertion
        if ndo:
            raise NotImplementedError(
                "IAO-based populations for NDOs is not implemented"
            )
        pmol = lo.iao.reference_mol(mol, minao=minao)
    else:
        pmol = mol

    # number of atoms
    natm = pmol.natm

    # AO labels
    ao_labels = pmol.ao_labels(fmt=None)

    # overlap matrix
    if pop_method == "mulliken":
        ovlp = s
    else:
        ovlp = np.eye(pmol.nao_nr())

    def get_weights(mo: np.ndarray, mocc: np.ndarray) -> np.ndarray:
        """
        this function computes the full set of population weights
        """
        if pop_method in ("becke", "hirshfeld"):
            # population weights of orb
            return _population_grid(charge_matrix, mo)
        else:
            # mulliken population of each orbital, per basis function
            overlap_mo = contract("ji,jp->ip", ovlp, mo)
            pop = mocc[None, :] * mo * overlap_mo
            # population weights of pop
            return _population_mul(natm, ao_labels, pop)

    # init population weights array
    weights = []

    # becke / hirshfeld charge matrix, same for both spins
    if pop_method in ("becke", "hirshfeld"):
        if getattr(pmol, "pbc_intor", None):
            raise NotImplementedError(
                f'Grid-based scheme "{pop_method}" for PBC systems'
            )
        charge_matrix = _grid_charge_matrix(mol, mf, dft_calc, pop_method)

    # loop over spin
    for i, spin_mo in enumerate((alpha, beta)):

        # get mo coefficients and occupation
        if pop_method == "mulliken":
            mo = mo_coeff[i][:, spin_mo]
        elif pop_method == "lowdin":
            mo = contract(
                "ki,kl,lj->ij",
                lo.orth.orth_ao(pmol, method="lowdin", pre_orth_ao=None, s=s),
                s,
                mo_coeff[i][:, spin_mo],
            )
        elif pop_method == "lowdin_ano":
            mo = contract(
                "ki,kl,lj->ij",
                lo.orth.orth_ao(pmol, method="lowdin", pre_orth_ao="ANO", s=s),
                s,
                mo_coeff[i][:, spin_mo],
            )
        elif pop_method == "meta_lowdin":
            mo = contract(
                "ki,kl,lj->ij",
                lo.orth.orth_ao(pmol, method="meta_lowdin", s=s),
                s,
                mo_coeff[i][:, spin_mo],
            )
        elif pop_method == "iao":
            iao = lo.iao.iao(mol, mo_coeff[i][:, spin_mo], minao=minao)
            iao = lo.vec_lowdin(iao, s)
            mo = contract("ki,kl,lj->ij", iao, s, mo_coeff[i][:, spin_mo])
        elif pop_method in ["becke", "hirshfeld"]:
            mo = mo_coeff[i][:, spin_mo]
        else:
            raise ValueError(
                f"invalid pop_method: {pop_method}. valid choices: `mulliken`, "
                "`lowdin`, `lowdin_ano`, `meta_lowdin`, `iao`, `becke`, or `hirshfeld`"
            )
        mocc = mo_occ[i][spin_mo]

        # get weights
        weights.append(get_weights(mo, mocc))

        # closed-shell reference
        if rhf:
            weights.append(weights[0].copy())
            break

    # verbose print
    if 0 < verbose:
        labels = [f"{pmol.atom_pure_symbol(k)}{k}" for k in range(pmol.natm)]

        # atomic populations (sum over both spins, also correct for rhf)
        total = np.sum(weights[0], axis=0) + np.sum(weights[1], axis=0)
        logger.info("\n *** atomic population ***")
        for k in range(pmol.natm):
            logger.info(f"  {labels[k]:>8s}   {total[k]:10.5f}")
        logger.info(f"  {'sum':>8s}   {np.sum(total):10.5f}")

        # full weight matrix to file (alpha only for rhf, since beta is identical)
        filename = _unique_filename(f"pop_weights_{pop_method}")
        try:
            with open(filename, "w") as f:
                f.write(
                    "# partial population weights"
                    + (
                        " (rhf reference: beta weights identical to alpha)\n"
                        if rhf
                        else "\n"
                    )
                )
                f.write(
                    f"# {'spin':>4s} {'MO':>6s} "
                    + " ".join(f"{l:>10s}" for l in labels)
                    + "\n"
                )
                for i, spin_mo in enumerate((alpha, beta)):
                    for m, j in enumerate(spin_mo):
                        f.write(
                            f"  {'a' if i == 0 else 'b':>4s} {j:>6d} "
                            + " ".join(f"{w:10.5f}" for w in weights[i][m])
                            + "\n"
                        )
                    if rhf:
                        break
                # atomic population (sum over both spins)
                f.write(
                    f"  {'tot':>4s} {'-':>6s} "
                    + " ".join(f"{w:10.5f}" for w in total)
                    + "\n"
                )
            logger.info(f"\n full population weight matrix written to {filename}")
        except OSError as err:
            # a failed write of this diagnostic file should not abort the decomposition
            logger.info(
                f"\n WARNING: could not write population weight matrix to {filename} "
                f"({type(err).__name__}: {err})"
            )
    # end verbose print

    return weights


def _unique_filename(stem: str, ext: str = ".txt") -> str:
    """
    this function returns f"{stem}{ext}" if it does not exist, otherwise
    f"{stem}_{n}{ext}" with n one larger than the highest existing number.
    on any error, a warning is issued and f"{stem}{ext}" is returned
    """
    filename = f"{stem}{ext}"
    try:
        import os
        import re

        if not os.path.exists(filename):
            return filename
        directory = os.path.dirname(stem) or "."
        pattern = re.compile(
            rf"^{re.escape(os.path.basename(stem))}_(\d+){re.escape(ext)}$"
        )
        numbers = [
            int(match.group(1))
            for name in os.listdir(directory)
            if (match := pattern.match(name))
        ]
        return f"{stem}_{max(numbers, default=0) + 1}{ext}"
    except Exception as err:
        logger.info(
            f"\n WARNING: could not determine a unique filename "
            f"({type(err).__name__}: {err}); falling back to {filename}, "
            "which may overwrite an existing file"
        )
        return filename


def _population_mul(
    natm: int, ao_labels: list[tuple[int, str, str, str]], pop: np.ndarray
) -> np.ndarray:
    """
    this function returns the mulliken populations on the individual atoms
    """
    # init populations
    populations = np.zeros((pop.shape[1], natm), dtype=np.float64)

    # loop over AOs
    for ao_pop, k in zip(pop, ao_labels):
        populations[:, k[0]] += ao_pop

    return populations


def _population_grid(charge_matrix: np.ndarray, orbs: np.ndarray) -> np.ndarray:
    """
    this function returns the becke populations on the individual atoms
    """
    # calculate populations
    populations = contract("mi,amn,ni->ia", orbs, charge_matrix, orbs)

    return populations


def _grid_charge_matrix(
    mol: gto.Mole,
    mf: Union[scf.hf.SCF, dft.rks.KohnShamDFT],
    dft_calc: bool,
    pop_method: str,
) -> np.ndarray:
    """
    this function returns the charge matrices
    M^A_mn = int w_A(r) chi_m(r) chi_n(r) dr, with w_A the becke cell function
    (pop_method = "becke") or the hirshfeld weight rho0_A / sum_B rho0_B
    (pop_method = "hirshfeld"), rho0_A being the spherically averaged
    free-atom densities as in pyscf.scf.hirshfeld (scf.hf.init_guess_by_atom)
    """
    if dft_calc:
        grid_coords, grid_weights = mf.grids.get_partition(mol, concat=False)
        ni = mf._numint
    else:
        mf_grid = mol.RKS()
        grid_coords, grid_weights = mf_grid.grids.get_partition(mol, concat=False)
        ni = mf_grid._numint
    natm, nao = mol.natm, mol.nao_nr()
    if pop_method == "hirshfeld":
        # free-atom density matrices (atom-diagonal blocks used below)
        dm0 = scf.hf.init_guess_by_atom(mol)
        aoslices = mol.aoslice_by_atom()[:, 2:]
    charge_matrix = np.zeros([natm, nao, nao], dtype=np.float64)
    # loop over the atomic grids, which together form the molecular grid
    for j in range(natm):
        ao = ni.eval_ao(mol, grid_coords[j], deriv=0)
        # weights of grid j for each atom
        w = np.zeros([natm, grid_weights[j].size], dtype=np.float64)
        if pop_method == "becke":
            # grid j contributes to atom j only
            atoms = [j]
            w[j] = grid_weights[j]
        else:
            # grid j contributes to all atoms, according to the free-atom densities
            atoms = range(natm)
            rho0 = np.empty_like(w)
            for a, (p0, p1) in enumerate(aoslices):
                rho0[a] = contract(
                    "pi,ij,pj->p", ao[:, p0:p1], dm0[p0:p1, p0:p1], ao[:, p0:p1]
                )
            rho0_tot = np.sum(rho0, axis=0)
            # same screening as pyscf.scf.hirshfeld
            mask = rho0_tot > 1.0e-20
            w[:, mask] = grid_weights[j][mask] * rho0[:, mask] / rho0_tot[mask]
        for a in atoms:
            aow = np.einsum("pi,p->pi", ao, w[a])
            charge_matrix[a] += contract("ki,kj->ij", aow, ao)

    return charge_matrix
