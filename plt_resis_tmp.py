from math import sqrt, exp, pi, pow, cos
import numpy as np
from matplotlib import pyplot as plt

def calc_cap_depth(x: np.ndarray):
    return -1.0/np.abs(x+0.5)
def norm(v, vmin, vmax):
    return (v-vmin) / (vmax-vmin)
def calc_surface_value(y, yc, ymax, vmax) -> float:
    return vmax * cos(pi/(2.0*(ymax-yc))*(y-yc))
def calc_v(x:list[float],y:list[float],):
    ymin, ymax = min(y), max(y)
    v_ls = np.zeros((len(y), len(x))).tolist()
    yc = 2.5
    for j, _x in enumerate(x):
        for i, _y in enumerate(y):
            _d = calc_cap_depth(_x)
            v = 0.0
            if _y > yc:
                vmax = -norm(_y, _d*0.5, ymax)
                v = calc_surface_value(_y, yc, ymax, vmax)
            elif _y < _d:
                v = 1.0 - 0.5 * norm(_y, ymin, _d)
            else:
                v = -norm(_y, _d*0.5, ymax)
            v_ls[i][j] = v            
    return v_ls


x = np.linspace(-1.0, 1.0, 1000).tolist()
y = np.linspace(-25.0, 5.0, 1000).tolist()
v_ls = calc_v(x, y)

fig, ax = plt.subplots()
ax.pcolormesh(x,y,v_ls,cmap="Spectral")
fig.savefig("tmp.png",dpi=300)