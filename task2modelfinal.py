import numpy as np
import matplotlib.pyplot as plt


R = 33
W = 10
L = 37
half_L = L / 2
theta_straight = np.radians(12)
theta_turn = np.radians(42)


x_min, x_max = -(half_L + R + W), (half_L + R + W)
y_min, y_max = -(R + W + 5), (R + W + 5)
x_vals = np.linspace(x_min, x_max, 600)
y_vals = np.linspace(y_min, y_max, 600)
X, Y = np.meshgrid(x_vals, y_vals)


def in_stadium(x, y, half_L, r):
    ax = np.abs(x)
    ay = np.abs(y)
    rect = (ax <= half_L) & (ay <= r)

    dx = np.maximum(ax - half_L, 0.0)
    cap = (dx**2 + ay**2) <= r**2
    return rect | cap


def is_point_in_track(x, y):
    inner = in_stadium(x, y, half_L, R)
    outer = in_stadium(x, y, half_L, R + W)
    return outer & (~inner)


def distance_to_inner_boundary(x, y):
    ax = np.abs(x)
    ay = np.abs(y)

    on_straight = ax <= half_L
    on_turn = ~on_straight

    d = np.zeros_like(x, dtype=float)

    d[on_straight] = np.maximum(0.0, ay[on_straight] - R)

    cx = np.sign(x[on_turn]) * half_L
    dx = x[on_turn] - cx
    dy = y[on_turn]
    d[on_turn] = np.maximum(0.0, np.hypot(dx, dy) - R)

    return d

def z_krylatskoe_normal(x, y, blend=0.0):

    in_track = is_point_in_track(x, y)
    z = np.full_like(x, np.nan, dtype=float)
    if not np.any(in_track):
        return z

    d = distance_to_inner_boundary(x, y)

    theta = np.full_like(x, theta_straight, dtype=float)

    ax = np.abs(x)
    on_turn = np.abs(x) > half_L
    if np.any(on_turn):
        cx = np.sign(x[on_turn]) * half_L
        alpha = np.arctan2(y[on_turn], x[on_turn] - cx)

        t = 1.0 - np.abs(np.sin(alpha))

        theta_turn_local = theta_straight + t * (theta_turn - theta_straight)
        theta[on_turn] = theta_turn_local

    if blend > 0.0:
        s = np.clip((ax - (half_L - blend)) / (2*blend), 0.0, 1.0)
        theta = (1 - s) * theta_straight + s * theta

    z[in_track] = d[in_track] * np.tan(theta[in_track])
    return z


def gradient_z(x, y, delta=1e-3):
    dz_dx = (z_krylatskoe_normal(x + delta, y) - z_krylatskoe_normal(x - delta, y)) / (2 * delta)
    dz_dy = (z_krylatskoe_normal(x, y + delta) - z_krylatskoe_normal(x, y - delta)) / (2 * delta)
    return dz_dx, dz_dy

# ================================
#   (p, d) -> (x, y)
#   внутренняя кромка: две прямые L и два полуокружности R

P = 2*L + 2*np.pi*R

def _inner_point_and_theta(p):
    """
    Точка на внутренней кромке и 'угол' θ для виража.
    p — длина дуги против часовой стрелки от нижней точки левого виража (-L/2, -R).
    """
    p = np.mod(p, P)

    if p < L:
        # нижняя прямая: слева (-L/2,-R) -> вправо (L/2,-R)
        x = -half_L + p
        y = -R
        theta = -np.pi/2
        seg = 'bottom'
    elif p < L + np.pi*R:
        # правый вираж: снизу -> вверх
        s = p - L
        theta = -np.pi/2 + s / R
        x = half_L + R*np.cos(theta)
        y = R*np.sin(theta)
        seg = 'right'
    elif p < 2*L + np.pi*R:
        # верхняя прямая: справа (L/2,R) -> влево (-L/2,R)
        s = p - (L + np.pi*R)
        x = half_L - s
        y = R
        theta = np.pi/2
        seg = 'top'
    else:
        s = p - (2*L + np.pi*R)
        theta = np.pi/2 + s / R
        x = -half_L + R*np.cos(theta)
        y = R*np.sin(theta)
        seg = 'left'
    return x, y, theta, seg

def frame_at_p(p):
    """
    Ортонормальный базис на внутренней кромке стадиона:
    t_hat — касательный (направление роста p),
    n_hat — наружный нормальный (в сторону полотна).
    Возвращает: (tx,ty), (nx,ny)
    """
    x_in, y_in, theta, seg = _inner_point_and_theta(p)

    if seg == 'bottom':
        tx, ty =  1.0, 0.0
        nx, ny =  0.0,-1.0
    elif seg == 'top':
        tx, ty = -1.0, 0.0
        nx, ny =  0.0, 1.0
    else:
        # на вираже: центр в (±L/2,0), радиальная нормаль наружу
        tx, ty = -np.sin(theta),  np.cos(theta)
        nx, ny =  np.cos(theta),  np.sin(theta)
    return (tx, ty), (nx, ny)

def inner_point_at_p(p):
    x_in, y_in, _, _ = _inner_point_and_theta(p)
    return x_in, y_in


def pd_to_xy(p, d):
    """
    Координаты точки полотна, отступив d по наружной нормали от внутренней кромки в месте p.
    p отсчитывается ПРОТИВ часовой стрелки, p=0 -> (-L/2, -R)
    """
    (tx, ty), (nx, ny) = frame_at_p(p)
    x_c, y_c = inner_point_at_p(p)
    x = x_c + d * nx
    y = y_c + d * ny
    return x, y, (tx, ty), (nx, ny)


def simulate_ball_trajectory(x0, y0, vx0=0.0, vy0=0.0, dt=0.01, steps=4000, g=9.81):
    x, y = x0, y0
    vx, vy = vx0, vy0

    traj_x, traj_y, traj_z = [], [], []

    for _ in range(steps):
        if not is_point_in_track(x, y):
            break

        dz_dx, dz_dy = gradient_z(x, y)

        ax = -g * dz_dx
        ay = -g * dz_dy

        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt

        z = z_krylatskoe_normal(x, y)

        traj_x.append(x)
        traj_y.append(y)
        traj_z.append(z)

    return np.array(traj_x), np.array(traj_y), np.array(traj_z)

Z = z_krylatskoe_normal(X, Y)

# p0 — расстояние от стартовой линии вдоль внутренней кромки (м),
# d0 — отступ наружу от кромки (м), 0 <= d0 <= W.
p0 = 110.0
d0 = 7

x0, y0, (tx, ty), (nx, ny) = pd_to_xy(p0, d0)

v0 = 5.0
vx0 = v0 * tx
vy0 = v0 * ty

if is_point_in_track(x0, y0):
    traj_x, traj_y, traj_z = simulate_ball_trajectory(x0, y0, vx0, vy0)
else:
    print("Стартовая точка вне полотна трека!")
    traj_x, traj_y, traj_z = [], [], []

dt = 0.01
t = np.arange(len(traj_x)) * dt

fig = plt.figure(figsize=(16, 10))
ax = fig.add_subplot(111, projection='3d')
ax.set_box_aspect([2, 1, 0.3])

surf = ax.plot_surface(X, Y, Z, cmap='plasma', edgecolor='none', alpha=0.7)

ax.scatter([x0], [y0], [z_krylatskoe_normal(x0, y0)], s=50, color='k', label='Старт (p,d)')

if len(traj_x) > 0:
    ax.plot(traj_x, traj_y, traj_z, linewidth=2, color='black', label='Траектория шарика')
    ax.legend()

ax.set_title('Движение шарика по треку "Крылатское"\nСтарт в системе (p,d), скорость вдоль кромки')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z (высота)')
ax.view_init(elev=25, azim=-120)
plt.tight_layout()
plt.show()

if len(traj_x) > 0:
 # x(t)
    fig_x = plt.figure(figsize=(9, 4.5))
    plt.plot(t, traj_x)
    plt.xlabel("t, с")
    plt.title("x(t)")
    plt.ylabel("x, м")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()

    # y(t)
    fig_y = plt.figure(figsize=(9, 4.5))
    plt.plot(t, traj_y)
    plt.title("y(t)")
    plt.xlabel("t, с")
    plt.ylabel("y, м")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()

    # z(t)
    fig_z = plt.figure(figsize=(9, 4.5))
    plt.plot(t, traj_z)
    plt.title("z(t)")
    plt.xlabel("t, с")
    plt.ylabel("z, м")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()

xi, yi = inner_point_at_p(0.0)
print("p=0 ->", xi, yi)
