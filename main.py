from typing import Iterable, Tuple, List, Dict, Optional, TypeAlias, Literal, Union, final
from os import PathLike, makedirs
from pathlib import Path
from math import pi, degrees, atan2, sqrt, pow
import re

import numpy as np
from pyproj import Transformer
import pygmt
from mtpy.core.mt import MT
from matplotlib import cm, colors

from settings import (PROJ,
                      RECT_CRS,
                      WGS_CRS,
                      SCALE_PT,
                      NPTS,
                      CMAP_APPRESIS,
                      CMAP_SKEW,
                      BETA_MIN,
                      BETA_MAX,
                      GRID_SPACING,
                      SCALE_ARROW,
                      TOL_DEFAULT,
                      TOPO_GRID_SPACING,
                      TOPO_LINE_SPACING,
                      TOPO_ANNOTATION_SPACING,
                      TOPO_TRANSPARENCY,
                      REGION,
                      APPRESIS_COLORBAR_MINMAX,
                      MODEL_CENTER,
                      OBS_PROPS)
from utils import DATA, FreqRange, Impedance, ApparentResis, Tipper, PhaseTensor, Location, MTData, generate_mpl_cpt, get_close_index, calc_pt_determinants, clip_value

WGS84: final = "epsg:4326"
RECT: final = "epsg:3100"
WGS2RECT = Transformer.from_crs(WGS84, RECT, always_xy=True)

UniqueDATA: TypeAlias = DATA

# 観測点
# PT, Apprho, arrowの地図

def generate_location(mt: MT) -> Location:
    """_summary_

    Args:
        mt (MT): _description_

    Returns:
        Location: _description_
    """
    location = Location(lng=mt.longitude,
                        lat=mt.latitude)
    return location

def generate_impedance(mt: MT, freq: float, tol: float=1.0e-8) -> Optional[DATA[Impedance]]:
    """_summary_

    Args:
        mt (MT): _description_
        freq (float): _description_
        tol (float, optional): _description_. Defaults to 1.0e-8.

    Raises:
        RuntimeError: _description_

    Returns:
        Union[Impedance, List[Impedance]]: _description_
    """
    coeff: Optional[float] = None
    if mt.Z.units == "mt":
        coeff = 1.25663706e-3
    elif mt.Z.units == "ohm":
        coeff = 1.0
    else:
        raise RuntimeError
    freq_arr = mt.frequency
    idx_ls = get_close_index(mt.frequency, freq, tol)
    if not idx_ls:
        return None
    impedance_ls = []
    for idx in idx_ls:
        z_arr = mt.impedance[idx]
        zxx: complex = coeff * z_arr[0][0]
        zxy: complex = coeff * z_arr[0][1]
        zyx: complex = coeff * z_arr[1][0]
        zyy: complex = coeff * z_arr[1][1]
        impedance = Impedance(freq=freq_arr[idx],
                              zxx=zxx,
                              zxy=zxy,
                              zyx=zyx,
                              zyy=zyy)
        impedance_ls.append(impedance)
    if len(impedance_ls)==1:
        return impedance_ls[0]
    return impedance_ls

def generate_appresis(mt: MT, freq: float, tol: float=1.0e-8) -> Optional[DATA[ApparentResis]]:
    """_summary_

    Args:
        mt (MT): _description_
        freq (float): _description_
        tol (float, optional): _description_. Defaults to 1.0e-8.

    Returns:
        Union[ApparentResis, List[ApparentResis]]: _description_
    """
    freq_arr = mt.frequency
    idx_ls = get_close_index(freq_arr, freq, tol)
    if not idx_ls:
        return None
    rxx_arr = mt.Z.res_xx
    rxy_arr = mt.Z.res_xy
    ryx_arr = mt.Z.res_yx
    ryy_arr = mt.Z.res_yy
    appresis_ls = []
    for idx in idx_ls:
        appresis = ApparentResis(freq_arr[idx],
                                 rxx_arr[idx],
                                 rxy_arr[idx],
                                 ryx_arr[idx],
                                 ryy_arr[idx])
        appresis_ls.append(appresis)
    if len(appresis_ls)==1:
        return appresis_ls[0]
    return appresis_ls

def generate_tipper(mt: MT, freq: float, tol: float=1.0e-8) -> Optional[DATA[Tipper]]:
    """Generate tipper class

    Args:
        mt (MT): _description_
        freq (float): _description_
        tol (float, optional): _description_. Defaults to 1.0e-8.

    Returns:
        Union[Tipper, List[Tipper]]: _description_
    """
    freq_arr = mt.frequency
    idx_ls = get_close_index(freq_arr, freq, tol=tol)
    if not idx_ls:
        return None
    tipper_arr = mt.tipper
    tipper_ls = []
    for idx in idx_ls:
        txr = tipper_arr[idx][0][0].real
        txi = tipper_arr[idx][0][0].imag
        tyr = tipper_arr[idx][0][1].real
        tyi = tipper_arr[idx][0][1].imag
        tipper = Tipper(freq=freq_arr[idx],
                        txr=txr,
                        txi=txi,
                        tyr=tyr,
                        tyi=tyi)
        tipper_ls.append(tipper)
    if len(tipper_ls)==1:
        return tipper_ls[0]
    return tipper_ls

def generate_phase_tensor(mt: MT, freq: float, tol: float=1.0e-8) -> Optional[DATA[PhaseTensor]]:
    freq_arr = mt.frequency
    idx_ls = get_close_index(freq_arr, freq, tol=tol)
    if not idx_ls:
        return None
    pt = mt.pt
    pt_arr = pt.pt
    pt_ls = []
    for idx in idx_ls:
        pxx: float = pt_arr[idx][0][0]
        pxy: float = pt_arr[idx][0][1]
        pyx: float = pt_arr[idx][1][0]
        pyy: float = pt_arr[idx][1][1]
        ivt = calc_pt_determinants(pxx, pxy, pyx, pyy)
        phase_tensor = PhaseTensor(freq=freq_arr[idx],
                                   pxx=pxx,
                                   pxy=pxy,
                                   pyx=pyx,
                                   pyy=pyy,
                                   ivt=ivt)
        pt_ls.append(phase_tensor)
    if len(pt_ls)==1:
        return pt_ls[0]
    return pt_ls

def extract_mtpy_by_freq(mt: MT,
                         freq: float,
                         tol: float=1.0e-8) -> Optional[MTData]:
    location = generate_location(mt)
    impedance = generate_impedance(mt, freq, tol=tol)
    appresis = generate_appresis(mt, freq, tol=tol)
    tipper = generate_tipper(mt, freq, tol=tol)
    phase_tensor = generate_phase_tensor(mt, freq, tol=tol)
    if None in (location, impedance, appresis, tipper, phase_tensor):
        return None
    data = MTData(freq_range=FreqRange(freq=freq, tol=tol),
                  location=location,
                  impedance=impedance,
                  appresis=appresis,
                  tipper=tipper,
                  phase_tensor=phase_tensor,)
    return data

def generate_region(locations: Iterable[Location]) -> List[float]:
    lons = [loc.lng for loc in locations]
    lats = [loc.lat for loc in locations]
    lon_min, lon_max = min(lons), max(lons)
    lat_min, lat_max = min(lats), max(lats)
    margin = 0.2 * max(lon_max - lon_min, lat_max - lat_min)
    region = [lon_min-margin, lon_max+margin, lat_min-margin, lat_max+margin]
    return region

def generate_grid(apprhoes: Iterable[ApparentResis],
                  locations: Iterable[Location],
                  element: str="XY",
                  region: Optional[List[float]]=None,) -> Tuple[np.ndarray, List]:
    # generate grid
    lons = [loc.lng for loc in locations]
    lats = [loc.lat for loc in locations]
    rhoes = []
    if element == "XX":
        rhoes = [rho.rxx for rho in apprhoes]
    if element == "XY":
        rhoes = [rho.rxy for rho in apprhoes]
    if element == "YX":
        rhoes = [rho.ryx for rho in apprhoes]
    if element == "YY":
        rhoes = [rho.ryy for rho in apprhoes]
    assert rhoes
    cachefile = "tmp_apprho.xyz"
    xyz = np.column_stack([lons,
                           lats,
                           np.log10(rhoes)])
    np.savetxt(cachefile, xyz, fmt="%.6f %.6f %.6e")
    grid = pygmt.surface(
                data=cachefile,
                region=REGION,
                spacing=GRID_SPACING,
                )
    return grid, region

def paint_app_resis(fig: pygmt.Figure,
                    apprhoes: Iterable[ApparentResis],
                    locations: Iterable[Location],
                    element: str="XY",
                    region: Optional[List[float]]=REGION) -> pygmt.Figure:
    """Paint figure by apparent resistivity

    Args:
        fig (pygmt.Figure): Figure to paint apparent resistivity map 
        apprhoes (Iterable[ApparentResis]): Apparent resistivity data

    Returns:
        pygmt.Figure: Figure on which apparent resistivity painted
    """
    grid, region = generate_grid(apprhoes, locations, element, region=REGION)
    pygmt.makecpt(cmap=CMAP_APPRESIS,
                  series=APPRESIS_COLORBAR_MINMAX,
                  reverse=True)
    fig.grdimage(grid=grid,
                 region=region,
                 projection=PROJ,
                 frame=["a", "WSen"],
                 )
    fig.colorbar(frame='x+l"Log apparent resistivity"')
    return fig

def plt_single_arrow(fig: pygmt.Figure,
                     tipper: Tipper,
                     location: Location) -> pygmt.Figure:
    """Plot induction arrow

    Args:
        fig (pygmt.Figure): _description_
        tipper (Tipper): _description_
        location (Location): _description_

    Returns:
        pygmt.Figure: _description_
    """
    # https://www.pygmt.org/dev/gallery/lines/vector_heads_tails.html
    xc, yc = WGS2RECT.transform(location.lng, location.lat)
    xend = xc - tipper.tyr * SCALE_ARROW
    yend = yc - tipper.txr * SCALE_ARROW
    length = sqrt(pow(xend-xc,2)+pow(yend-yc,2))
    #lngend, latend = WGS2RECT.transform(xend, yend, direction="INVERSE")
    angle = degrees(atan2(yend-yc, xend-xc))
    fig.plot(data=[[location.lng, location.lat, angle, length]],
             style="v0.4c+e",
             pen="1p,#dc143c",
             fill="#ffc0cb",
             transparency=50.0
             )
    return fig

def plt_arrows(fig: pygmt.Figure,
                         tippers: Iterable[ApparentResis],
                         locations: Iterable[Location]) -> pygmt.Figure:
    """Plot induction arrrows

    Args:
        fig (pygmt.Figure): _description_
        tippers (Iterable[ApparentResis]): _description_
        locations (Iterable[Location]): _description_

    Returns:
        pygmt.Figure: _description_
    """
    assert len(tippers) == len(locations)
    for tipper, location in zip(tippers, locations):
        fig = plt_single_arrow(fig, tipper, location)
    return fig

def generate_polygon(location: Location,
                     pt: PhaseTensor,) -> np.ndarray:
    """Generate coordinate array of phase tensor ellipse

    Args:
        location (Location): instance of Location class
        pt (PhaseTensor): instance of PhaseTensor class

    Returns:
        np.ndarray: 2×n array containing coordinates of phase tensor ellipse.
    """
    gamma = np.linspace(0, 2*np.pi, NPTS)
    ivt = pt.ivt
    ex = ivt.J0*np.cos(gamma-2.0*ivt.beta) + ivt.J2*np.cos(gamma-2.0*ivt.alpha)
    ey = ivt.J0*np.sin(gamma-2.0*ivt.beta) - ivt.J2*np.sin(gamma-2.0*ivt.alpha)
    pts = np.vstack([ex, ey])
    max_radius = np.max(np.sqrt((pts**2).sum(axis=0)))
    if max_radius == 0.0:
        max_radius = 1.0
    pts = pts / max_radius * SCALE_PT
    xc, yc = WGS2RECT.transform(location.lng, location.lat)
    xx = xc + pts[0, :]
    yy = yc + pts[1, :]
    lng, lat = WGS2RECT.transform(xx, yy, direction="INVERSE")
    return np.vstack([lng, lat]).T

def plt_single_pt(fig: pygmt.Figure,
                  poly: np.ndarray,
                  beta: float,
                  cmap: colors.Colormap,
                  norm: colors.Normalize,
                  ) -> pygmt.Figure:
    rgba = cmap(norm(beta))
    hexcolor = colors.to_hex(rgba)
    fig.plot(x=poly[:, 0],
             y=poly[:, 1],
             pen="0.5p,black",
             close=True,
             fill=hexcolor,
             )
    return fig

def plt_pts(fig: pygmt.Figure,
            locations: Iterable[Location],
            pts: Iterable[PhaseTensor]) -> pygmt.Figure:
    """Plot multiple phase tensors

    Args:
        fig (pygmt.Figure): _description_
        locations (Iterable[Location]): _description_
        pts (Iterable[MT]): _description_

    Returns:
        pygmt.Figure: _description_
    """
    assert len(locations) == len(pts)
    # create colormap
    cmap = cm.get_cmap(CMAP_SKEW)
    beta_minmax = (BETA_MIN, BETA_MAX)
    generate_mpl_cpt(cmap, "skew.cpt", beta_minmax)
    pygmt.makecpt(cmap="skew.cpt", series=beta_minmax)
    norm = colors.Normalize(vmin=BETA_MIN, vmax=BETA_MAX)
    # plot
    for loc, pt in zip(locations, pts):
        poly = generate_polygon(loc, pt)
        fig = plt_single_pt(fig, poly, degrees(pt.ivt.beta), cmap, norm)
    fig.colorbar(
        cmap="skew.cpt",
        position="JBR+o0.5c/0.5c+w6c/0.3c+h",
        frame='af+l"Skew"')
    return fig

def remove_dupilicated_mtdata(mtdata: DATA[MTData]) -> UniqueDATA:
    for m in vars(mtdata):
        attr = getattr(mtdata, m)
        if isinstance(attr, list):
            setattr(mtdata, m, attr[0])
    return mtdata

def plt_map_by_freq(mt_ls: Iterable[MT],
                    freq: float,
                    savedir: Optional[PathLike],
                    tol: float = 1.0e-8,
                    plt_value: List[Literal["rho", "pt", "arrow"]]=["rho", "pt", "arrow"]
                    ) -> pygmt.Figure:
    mtdata_ls: List[MTData] = []
    for mt in mt_ls:
        mtdata = extract_mtpy_by_freq(mt, freq, tol)
        if mtdata is None:
            continue
        mtdata: UniqueDATA = remove_dupilicated_mtdata(mtdata)
        mtdata_ls.append(mtdata)
    if not mtdata_ls:
        raise RuntimeError
    for ii in ("XX", "XY", "YX", "YY"):
        fig = pygmt.Figure()
        if "rho" in plt_value:
            fig = paint_app_resis(fig,
                                [mtdata.appresis for mtdata in mtdata_ls],
                                [mtdata.location for mtdata in mtdata_ls],
                                element=ii,
                                region=REGION)
        fig.grdcontour(grid=f"@earth_relief_{TOPO_GRID_SPACING}", 
                    levels=TOPO_LINE_SPACING, 
                    annotation=TOPO_ANNOTATION_SPACING,
                    transparency=TOPO_TRANSPARENCY,
                    projection=PROJ)
        if "pt" in plt_value:
            fig = plt_pts(fig,
                        [mtdata.location for mtdata in mtdata_ls],
                        [mtdata.phase_tensor for mtdata in mtdata_ls],
                        )
        if "arrow" in plt_value:
            fig = plt_arrows(fig,
                            [mtdata.tipper for mtdata in mtdata_ls],
                            [mtdata.location for mtdata in mtdata_ls])
        if savedir is not None:
            makedirs(savedir, exist_ok=True)
            fpth = Path(savedir).joinpath("{:.4e}_{}".format(freq, ii)+".png")
            fig.savefig(str(fpth))
    return fig

def plt_map(mt_ls: Iterable[MT],
            frequencies: Iterable[float],
            savedir: PathLike,
            freq_tol: Optional[Dict[float, float]]=None,
            plt_value: List[Literal["rho", "pt", "arrow"]]=["rho", "pt", "arrow"]
            ) -> pygmt.Figure:
    if freq_tol is None:
        freq_tol = {freq: 1.0e-8 for freq in frequencies}
    elif any([freq not in freq_tol for freq in frequencies]):
        for freq in frequencies:
            freq_tol.setdefault(freq, TOL_DEFAULT)
    for freq in frequencies:
        print(freq)  #!
        plt_map_by_freq(mt_ls, freq, savedir, freq_tol[freq], plt_value)

def load_observe_dat(observe: PathLike="./observe.dat") -> Dict[int, Tuple[float, float]]:
    staid_ls: List[int] = []
    x_ls: List[float] = []
    y_ls: List[float] = []
    latc, lngc = MODEL_CENTER
    xc: float
    yc: float
    rect2wgs = Transformer.from_crs(RECT_CRS, WGS_CRS, always_xy=True)
    xc, yc = rect2wgs.transform(lngc, latc, direction="INVERSE")
    with open(observe, "r") as f:
        for l in f.readlines():
            m = re.search(r"(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", l)
            if m:
                StaID, _, _, Y, X = m.groups()
                StaID = int(StaID)
                if StaID > 1000:
                    continue
                staid_ls.append(int(StaID))
                x_ls.append(float(X)*1000.0 + xc)
                y_ls.append(float(Y)*1000.0 + yc)
    if None in (staid_ls, x_ls, y_ls):
        raise RuntimeError
    lng_ls, lat_ls = rect2wgs.transform(x_ls, y_ls)
    staid_lnglat: Dict[int, Tuple[float, float]] = {}
    for staid, lng, lat in zip(staid_ls, lng_ls, lat_ls):
        staid_lnglat.setdefault(staid, (lng, lat))
    return staid_lnglat

def plt_obs_sites(mt_ls: Iterable[MT],
                  fpth_ls: Iterable[Union[Path, str]],
                  savepth: PathLike,
                  observe: PathLike="./observe.dat"):
    fig = pygmt.Figure()
    fig.grdcontour(grid=f"@earth_relief_{TOPO_GRID_SPACING}", 
                    levels=TOPO_LINE_SPACING, 
                    annotation=TOPO_ANNOTATION_SPACING,
                    # transparency=TOPO_TRANSPARENCY,
                    frame="a",
                    projection=PROJ,
                    region=REGION)
    staid_lnglat = load_observe_dat(observe)
    for mt, fpth in zip(mt_ls, fpth_ls):
        prop = OBS_PROPS[str(fpth)]
        fig.plot(x=mt.longitude,
                 y=mt.latitude,
                 style=prop[1],
                 fill=prop[0],
                 pen="1p"
                 )
    for staid, (lng, lat) in staid_lnglat.items():
        fig.text(x=lng,
                 y=lat,
                 text=str(staid),
                 font="4p,Helvetica-Bold",
                 offset="0c/0.15c",
                 fill="white")
    fig.savefig(savepth)
    return

from utils import load_edi_from_dir
if __name__ == "__main__":
    ls = [r"/mnt/e/data_usu/MTData/Nishimatsu",
          r"/mnt/e/data_usu/MTData/Inoue_Takakura/EDI&TXT/2006年MT(高倉さんから)/usu",
          r"/mnt/e/data_usu/MTData/Inoue_Takakura/EDI&TXT/2021年北大AMT",
          r"/mnt/e/data_usu/MTData/Inoue_Takakura/EDI&TXT/2022年火山PJ",
          r"/mnt/e/data_usu/MTData/Inoue_Takakura/EDI&TXT/2022年北大AMT＆BBMT",]
    mt_ls, fpth_ls = load_edi_from_dir(ls, "remove_sites.txt")
    # freq_ls = [1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0, 100.0, 1.0e3]
    # freq_tol = {1.0e-3: 1.0e-4,
    #          1.0e-2: 1.0e-3,
    #          1.0e-1: 1.0e-2,
    #          1.0: 1.0e-1,
    #          1.0e1: 1.0,
    #          1.0e2: 10.0,
    #          1.0e3: 100.0}
    # plt_map(mt_ls, 
    #         freq_ls,
    #         "./pt_appresis",
    #         freq_tol,
    #         plt_value=["rho", "pt"]
    #         )
    # plt_map(mt_ls, 
    #         freq_ls,
    #         "./arrow_appresis",
    #         freq_tol,
    #         plt_value=["rho", "arrow"]
    #         )

    plt_obs_sites(mt_ls, fpth_ls, "obs.png", "observe.dat")
    pass