import math

R_E = 6378.137
h = 500 
r = h + R_E
mu = 398600.4418

def acc ():
    q_e = math.sqrt(r**2 + 0**2 + 0**2)
    q_x = r 
    v_x = 0
    a_x = (- mu * q_x) / q_e**3
    v_y = math.sqrt(mu/q_e)
    q_y = 0 
    count = 0 
    while count < 5677:
        time = 1
        q_e = math.sqrt(q_x**2 + q_y**2 + 0**2)
        v_x = v_x + a_x*time
        q_x = q_x + v_x*time + 0.5*a_x*time**2
        a_x = (- mu * q_x) / q_e**3
        q_y = q_y + time*v_y
        count +=1 
        a_y = (- mu * q_y) / q_e**3
        v_y = v_y + a_y * 1 

    state = f"[\n{q_x},\n{q_y},\n0,\n{v_x},\n{v_y},\n0\n]"
    print(state)
    dervi_state = f"[\ndx/dt,{v_x}\ndy/dt,{v_y}\ndz/dt,0\ndvx/dt,{a_x}\ndvy/dt,{a_y}\ndvz/dt,0\n]"
    print(dervi_state)

def period():
    q_e = math.sqrt(r**2 + 0**2 + 0**2)
    time = (2* math.pi * math.sqrt(q_e**3 / mu))
    print("t",time)


accelration = acc() 
time_period = period()