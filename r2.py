import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# -----------------------------
# Constants
# -----------------------------
MU = 398600.4418          # km^3/s^2
R_E = 6378.137            # km
H = 500                   # km

# Circular orbit radius
r0 = R_E + H

# Circular orbit velocity
v0 = np.sqrt(MU / r0)

# Initial state:
# [x, y, z, vx, vy, vz]
state0 = [
    r0,
    0,
    0,
    0,
    v0,
    0
]

# Orbital period
T = 2 * np.pi * np.sqrt(r0**3 / MU)

print("Orbital period:", T, "seconds")


# -----------------------------
# Two-body propagator
# -----------------------------
def two_body(t, state):

    x, y, z, vx, vy, vz = state

    r = np.sqrt(x**2 + y**2 + z**2)

    ax = -MU * x / r**3
    ay = -MU * y / r**3
    az = -MU * z / r**3

    return [
        vx,
        vy,
        vz,
        ax,
        ay,
        az
    ]


# -----------------------------
# Integrate one orbit
# -----------------------------
solution = solve_ivp(
    two_body,
    [0, T],
    state0,
    rtol=1e-9,
    atol=1e-9
)

# Extract trajectory
x = solution.y[0]
y = solution.y[1]
print(x,y)
# -----------------------------
# Plot orbit
# -----------------------------
plt.figure(figsize=(8, 8))
plt.plot(x, y)
plt.plot(0, 0, "o", markersize=12)

plt.xlabel("x (km)")
plt.ylabel("y (km)")
plt.title("500 km Circular Orbit")

plt.axis("equal")
plt.grid()

plt.show()