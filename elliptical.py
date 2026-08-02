import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt 

R_E = 6378.137 
h = 500 
mu = 398600.4418
r0 = R_E + h
p = 500 + R_E
a = 15000 + R_E
alpha = (p + a) / 2
v0 = np.sqrt(mu*(2/r0 - 1/alpha))

T = 2 * np.pi * np.sqrt(alpha**3 / mu)

state0 = [ 
    r0,
    0,
    0,
    0,
    v0,
    0
]

def two_body(t, state):
    x, y, z, vx, vy, vz = state
    r = np.sqrt(x**2 + y**2 + z**2)
    a_x = - mu * x / r**3
    a_y = - mu * y / r**3
    a_z = - mu * z / r**3
    return [ 
        vx,
        vy,
        vz,
        a_x,
        a_y,
        a_z
    ]

ans = solve_ivp(
    two_body,
    [0,T],
    state0,
    rtol=1e-10,
    atol=1e-10
)

x = ans.y[0]
y = ans.y[1]

plt.figure(figsize=(8,8))
plt.plot(x,y)
plt.plot(0,0,'o',markersize=15)
earth = plt.Circle((0,0),R_E)
plt.gca().add_patch(earth)

plt.xlabel("x km")
plt.ylabel("y km")
plt.title("Eclpise orbit")

plt.axis("equal")
plt.grid()

plt.show()