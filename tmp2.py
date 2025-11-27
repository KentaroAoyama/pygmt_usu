from math import atan, pi
from matplotlib import pyplot as plt
import numpy as np

alpha = 45.0 / 180.0 * pi
beta = 15.0 / 180.0 * pi

J0 = 1.0
J2 = 0.5

gamma = np.linspace(0.0, 2.0*pi, 100)

ex = J0*np.cos(gamma-2.0*beta) + J2*np.cos(gamma-2.0*alpha)
ey = J0*np.sin(gamma-2.0*beta) - J2*np.sin(gamma-2.0*alpha)

fig, ax = plt.subplots()
ax.scatter(ex, ey)
fig.savefig("tmp.png")