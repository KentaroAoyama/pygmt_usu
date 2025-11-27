from typing import Union, TypeVar, Optional, Iterable, Set
import dataclasses
from pathlib import Path
from os import PathLike
from math import pi, pow, atan, sqrt

import numpy as np
from matplotlib import colors
from mtpy.core.mt import MT

from constants import MU

V = TypeVar("MT")
DATA = Union[V, list[V]]

@dataclasses.dataclass
class FreqRange:
    freq: float
    tol: float

@dataclasses.dataclass
class Impedance:
    """Impedance class (unit: OHM)"""
    freq: float
    zxx: complex
    zxy: complex
    zyx: complex
    zyy: complex

@dataclasses.dataclass
class ApparentResis:
    """Apparent resistivity class (unit: OHM-m)"""
    freq: float
    rxx: float
    rxy: float
    ryx: float
    ryy: float

@dataclasses.dataclass
class Tipper:
    """Tipper class"""
    freq: float
    txr: float
    tyr: float
    txi: float
    tyi: float

@dataclasses.dataclass
class PTInvariants:
    J0: float
    J1: float
    J2: float
    J3: float
    alpha: float
    beta: float

@dataclasses.dataclass
class PhaseTensor:
    """ Phase tensor class"""
    freq: float
    pxx: float
    pxy: float
    pyx: float
    pyy: float
    ivt: PTInvariants

@dataclasses.dataclass
class Location:
    """Location containing latitude and longitude"""
    lat: float  # latitude
    lng: float  # longitude

@dataclasses.dataclass
class MTData:
    freq_range: FreqRange
    location: DATA[Location]
    impedance: DATA[Impedance]
    appresis: DATA[ApparentResis]
    tipper: DATA[Tipper]
    phase_tensor: DATA[PhaseTensor]

def load_remove_pth(remove_pth: PathLike) -> Set[Path]:
    pth_set: Set[Path] = set()
    with open(remove_pth, "r") as f:
        for l in f.readlines():
            l = l.replace("\n", "")
            pth_set.add(Path(l))
    return pth_set

def get_close_index(arr: np.ndarray, val: float, tol: float=1.0e-8) -> Optional[list[int]]:
    sorted_indices = np.argsort(np.abs(arr - val))
    return sorted_indices[np.where((np.abs(arr[sorted_indices]) - val) < tol)[0]].tolist()

def calc_app_resis(zii: complex, freq: float) -> float:
    """Calculate apparent resistivity by impedance tensor (in V/A, OHM)

    Args:
        zii (complex): _description_
        freq (float): _description_

    Returns:
        float: _description_
    """
    return abs(zii)**2 / (2.0 * pi * freq * MU)

def calc_pt_determinants(pxx: float,
                         pxy: float,
                         pyx: float,
                         pyy: float) -> PTInvariants:
    # Chave & Jones (2012), pp.134
    J1 = 0.5 * (pxx + pyy)
    J3 = 0.5 * (pxy - pyx)
    det = pxx * pyy - pxy * pyx
    J0 = sqrt(pow(J1,2)+pow(J3,2))
    J2 = sqrt(pow(J1,2) + pow(J3,2) - det)
    alpha = 0.5 * atan((pxy+pyx) / (pxx-pyy))
    beta = 0.5 * atan(J3 / J1)
    ivt = PTInvariants(J0=J0,
                       J1=J1,
                       J2=J2,
                       J3=J3,
                       alpha=alpha,
                       beta=beta)
    return ivt

def normalize(v, _min, _max) -> float:
    return (v-_min) / (_max - _min)

def generate_mpl_cpt(cmap: colors.Colormap,
                     filepth: PathLike,
                     minmax: tuple[float, float]) -> None:
    with open(filepth, "w") as f:
        n = 256
        v_ls = np.linspace(minmax[0], minmax[1], n)
        for i in range(n-1):
            r1, g1, b1, _ = cmap(i/n)
            r2, g2, b2, _ = cmap((i+1)/n)
            f.write(f"{v_ls[i]:.4f} {r1*255:.1f} {g1*255:.1f} {b1*255:.1f} "
                    f"{v_ls[i+1]:.4f} {r2*255:.1f} {g2*255:.1f} {b2*255:.1f}\n")
        f.write("B 0 0 0\nF 255 255 255\nN 128 128 128\n")

def load_edi(edi_path: Path) -> MT:
    mt = MT(edi_path)
    mt.read()
    return mt

def load_edi_from_dir(dirpth_ls: list[Path],
                      remove_pth: Optional[PathLike]=None) -> tuple[list[MT], list[Path]]:
    dirpth_ls: list[Path] = [Path(ls) for ls in dirpth_ls]
    fpth_ls: list[Path] = []
    mt_ls: list[MT] = []
    if remove_pth is not None:
        remove_sites = load_remove_pth(remove_pth)
    for dirpth in dirpth_ls:
        for fpth in dirpth.iterdir():
            if not ".edi" in str(fpth):
                continue
            if Path(fpth) in remove_sites:
                continue
            fpth_ls.append(fpth)
            mt_ls.append(load_edi(fpth))
            # idx += 1  #! TODO:
            # if idx == 10:  #! TODO:
            #     return mt_ls, fpth_ls #! TODO:
    return mt_ls, fpth_ls

def clip_value(vs: Iterable[float], vmin: float, vmax: float) -> Iterable[float]:
    for i, apprho in enumerate(vs):
        if apprho < vmin:
            vs[i] = vmin
        if apprho > vmax:
            vs[i] = vmax
    return vs

if __name__ == "__main__":
    pass