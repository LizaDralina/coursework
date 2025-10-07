import math


def check_goal_collision(alpha_y, g, R0, V0x, V0y, xm, ym, xG, yG, Nx, Ny, a):

    ay = -g * alpha_y
    A = -0.5 * g * alpha_y * Ny
    B = V0x * Nx + V0y * Ny
    C = (xm - xG) * Nx + (ym - yG) * Ny
    D = B ** 2 - 4 * A * C

    if D < 0:
        return False

    sqrt_D = math.sqrt(D)
    denominator = -g * alpha_y * Ny

    t1 = (-B + sqrt_D) / denominator
    t2 = (-B - sqrt_D) / denominator

    t_star = None
    for t in [t1, t2]:
        if t > 0:

            v_dot_N = V0x * Nx + (V0y + ay * t) * Ny
            if v_dot_N < 0:
                if t_star is None or t < t_star:
                    t_star = t

    if t_star is None:
        return False

    x_star = xm + V0x * t_star
    y_star = ym + V0y * t_star + 0.5 * ay * t_star ** 2

    distance_squared = (x_star - xG) ** 2 + (y_star - yG) ** 2
    limit = (a / 2 - R0) ** 2

    return distance_squared <= limit


alpha_y = 0.01
g = 9.81
R0 = 0.1
V0x, V0y = 2.0, 3.0
xm, ym = 0.0, 0.0
xG, yG = 5.0, 5.0
Nx, Ny = 0.707, 0.707
a = 2.0

result = check_goal_collision(alpha_y, g, R0, V0x, V0y, xm, ym, xG, yG, Nx, Ny, a)
print("Шар попал в ворота:", result)

def simple_case(ym):
    alpha_y = 0.01
    g = 9.81
    R0 = 0.1
    V0x, V0y = 0.0, 0.0
    xm = 5.0
    xG, yG = 5.0, 0.0
    Nx, Ny = 0.0, 1.0
    a = 2.0

    result = check_goal_collision(alpha_y, g, R0, V0x, V0y, xm, ym, xG, yG, Nx, Ny, a)
    position = "над" if ym > yG else "под"
    print(f"Шар стартует {position} воротами (yₘ = {ym}): Попадание = {result}")

simple_case(ym=2.0)

simple_case(ym=-2.0)