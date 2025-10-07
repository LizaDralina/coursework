import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

# =========================
# ПАРАМЕТРЫ ТРЕКА (модель)

R = 33.0
W = 10.0
L = 37.0
half_L = L / 2.0
theta_straight = np.radians(12.0)
theta_turn     = np.radians(42.0)
BLEND = 4.0

def in_stadium(x, y, half_L, r):
    ax = np.abs(x); ay = np.abs(y)
    rect = (ax <= half_L) & (ay <= r)
    dx = np.maximum(ax - half_L, 0.0)
    cap = (dx**2 + ay**2) <= r**2
    return rect | cap

def is_point_in_track(x, y):
    inner = in_stadium(x, y, half_L, R)
    outer = in_stadium(x, y, half_L, R + W)
    return outer & (~inner)

def distance_to_inner_boundary(x, y):
    ax = np.abs(x); ay = np.abs(y)
    on_straight = ax <= half_L
    d = np.zeros_like(x, dtype=float)
    d[on_straight] = np.maximum(0.0, ay[on_straight] - R)
    on_turn = ~on_straight
    if np.any(on_turn):
        cx = np.sign(x[on_turn]) * half_L
        dx = x[on_turn] - cx
        dy = y[on_turn]
        d[on_turn] = np.maximum(0.0, np.hypot(dx, dy) - R)
    return d

def z_krylatskoe_normal(x, y, blend=0.0):
    in_track = is_point_in_track(x, y)
    z = np.full_like(x, np.nan, dtype=float)
    if not np.any(in_track): return z
    d = distance_to_inner_boundary(x, y)
    theta = np.full_like(x, theta_straight, dtype=float)
    ax = np.abs(x)
    on_turn = ax > half_L
    if np.any(on_turn):
        cx = np.sign(x[on_turn]) * half_L
        alpha = np.arctan2(y[on_turn], x[on_turn] - cx)
        t = 1.0 - np.abs(np.sin(alpha))
        theta[on_turn] = theta_straight + t * (theta_turn - theta_straight)
    if blend > 0.0:
        s = np.clip((ax - (half_L - blend)) / (2 * blend), 0.0, 1.0)
        theta = (1 - s) * theta_straight + s * theta
    z[in_track] = d[in_track] * np.tan(theta[in_track])
    return z

def z_surface_at(x, y, blend=BLEND):
    return z_krylatskoe_normal(np.array([x]), np.array([y]), blend=blend)[0]

image_width  = 2944
image_height = 1664
fov_h = 59.0
fov_v = 34.1

fx = (image_width/2) / np.tan(np.radians(fov_h/2))
fy = (image_height/2) / np.tan(np.radians(fov_v/2))
cx = image_width/2
cy = image_height/2
K = np.array([[fx, 0,  cx],
              [0,  fy, cy],
              [0,   0,  1]], dtype=float)

print(f"Intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

# =========================
# 2D↔3D СООТВЕТСТВИЯ

keypoints_correspondences = [
    {'pixel': [1098,  316], 'model': [-52,   0, 0]},
    {'pixel': [926,  160], 'model': [-60,   0, 6.5]},
    {'pixel': [2470, 1474], 'model': [-10, -33, 0]},
    {'pixel': [540, 898], 'model': [-40, -25,  0]},
    {'pixel': [39, 894], 'model': [-43, -35,  3]}
]
model_points = np.array([c['model'] for c in keypoints_correspondences], dtype=float)
pixel_points = np.array([c['pixel'] for c in keypoints_correspondences], dtype=float)

# =========================
# ПРОЕКЦИЯ

def project_3d_to_2d(point_3d, cam_pos, R_wc, K):
    point_cam = R_wc @ (point_3d - cam_pos)
    if point_cam[2] <= 0:
        return None
    uvw = K @ point_cam
    return uvw[:2] / uvw[2]

def reprojection_error(params, model_points, pixel_points, K):
    cam_pos = params[:3]
    R_wc = Rotation.from_euler('xyz', params[3:6]).as_matrix()
    errs = []
    for i, X in enumerate(model_points):
        uv = project_3d_to_2d(X, cam_pos, R_wc, K)
        if uv is not None:
            errs.extend(uv - pixel_points[i])
    return np.array(errs, dtype=float)

def find_initial_camera_position(corres):
    px, py = corres[0]['pixel']
    mx, my, mz = corres[0]['model']
    x_n = (px - cx) / fx
    y_n = (py - cy) / fy
    ray_cam = np.array([x_n, y_n, 1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)
    if ray_cam[2] != 0:
        t = (15.0 - mz) / ray_cam[2]
        return np.array([mx, my, mz], dtype=float) - t * ray_cam
    return np.array([-30.0, 20.0, 15.0], dtype=float)

initial_cam_pos = find_initial_camera_position(keypoints_correspondences)
initial_cam_rot = np.array([0.0, np.radians(-30.0), np.radians(-5.0)], dtype=float)
initial_guess = np.concatenate([initial_cam_pos, initial_cam_rot])

res = least_squares(lambda p: reprojection_error(p, model_points, pixel_points, K),
                    initial_guess, method='lm', ftol=1e-9, xtol=1e-9, verbose=1)

opt = res.x
cam_pos_opt = opt[:3]
R_wc_opt = Rotation.from_euler('xyz', opt[3:6]).as_matrix()
R_cw_opt = R_wc_opt.T

print("\n=== LM done ===")
print("cam_pos:", cam_pos_opt)
print("R_wc:\n", R_wc_opt)

errs = []
for i, X in enumerate(model_points):
    uv = project_3d_to_2d(X, cam_pos_opt, R_wc_opt, K)
    e = np.linalg.norm(uv - pixel_points[i]); errs.append(e)
    print(f"Pt{i+1}: target={pixel_points[i]}, proj={np.round(uv,1)}, err={e:.2f}px")
print(f"Mean reprojection error: {np.mean(errs):.2f}px")

# =========================
# ТРАССИРОВКА ЛУЧЕЙ → ПОВЕРХНОСТЬ

AABB_PAD = 8.0
x_min, x_max = -(half_L + R + W) - AABB_PAD, +(half_L + R + W) + AABB_PAD
y_min, y_max = -(R + W) - AABB_PAD,         +(R + W) + AABB_PAD
z_min, z_max = 0.0, 40.0

def project_pixel_to_track(u, v, cam_pos, R_cw,
                           max_steps=2000, step_size=0.25,
                           bisect_iters=14):
    """
    Возвращает точку пересечения луча пикселя (u,v) с поверхностью трека,
    либо None, если пересечения нет.
    """
    xn = (u - cx) / fx
    yn = (v - cy) / fy
    d_cam = np.array([xn, yn, 1.0], float)
    d_cam /= np.linalg.norm(d_cam)

    d = R_cw @ d_cam
    d /= np.linalg.norm(d)

    if d[2] >= 0:
        return None

    curr = cam_pos + 1e-3 * d

    def inside_box(P):
        return (x_min <= P[0] <= x_max) and (y_min <= P[1] <= y_max) and (z_min - 1 <= P[2] <= z_max + 1)

    z_s = z_surface_at(curr[0], curr[1])
    F_prev = np.inf if np.isnan(z_s) else (curr[2] - z_s)
    prev = curr.copy()
    nan_streak = 0

    for _ in range(max_steps):

        h = step_size if not np.isfinite(F_prev) else np.clip(abs(F_prev), 0.05, step_size)
        curr = curr + h * d

        if not inside_box(curr):
            return None

        z_s = z_surface_at(curr[0], curr[1])
        if np.isnan(z_s):
            nan_streak += 1
            if nan_streak > 200:
                return None
            prev = curr.copy()
            F_prev = np.inf
            continue
        nan_streak = 0

        F_curr = curr[2] - z_s
        if (F_prev > 0) and (F_curr <= 0):

            a, Fa = prev.copy(), F_prev
            b, Fb = curr.copy(), F_curr
            for _ in range(bisect_iters):
                m = 0.5 * (a + b)
                z_m = z_surface_at(m[0], m[1])
                if np.isnan(z_m):
                    a, Fa = m, np.inf
                    continue
                Fm = m[2] - z_m
                if Fm > 0: a, Fa = m, Fm
                else:      b, Fb = m, Fm
            z_b = z_surface_at(b[0], b[1])
            return np.array([b[0], b[1], z_b], float)

        prev = curr.copy()
        F_prev = F_curr

    return None

# =========================
# ЧТЕНИЕ 2D-ТРАЕКТОРИИ

def read_velo_data(filename, track_id_to_use=2):
    rows = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            p = line.strip().split(',')
            if len(p) < 5: continue
            try:
                t = float(p[0]); tid = int(p[1]); x = float(p[3]); y = float(p[4])
            except ValueError:
                continue
            if tid == track_id_to_use:
                rows.append((t, x, y))
    return np.array(rows, dtype=float) if rows else np.zeros((0,3))

csv_path = 'velo_tracklines_25_05_09.csv'
track_id_to_use = 2
invert_v_csv = True

raw = read_velo_data(csv_path, track_id_to_use)
print(f"\nLoaded {len(raw)} points for track_id={track_id_to_use}")

# =========================
# ПРОЕКЦИЯ ПИКСЕЛЕЙ НА ПОВЕРХНОСТЬ

pts3d = []
rays = []
miss = 0
for t, u, v in raw:
    v_eff = image_height - v if invert_v_csv else v
    P = project_pixel_to_track(u, v_eff, cam_pos_opt, R_cw_opt)
    if P is None:
        pts3d.append([np.nan, np.nan, np.nan]); miss += 1
    else:
        pts3d.append(P); rays.append((cam_pos_opt.copy(), P.copy()))
pts3d = np.array(pts3d, float) if len(pts3d) else np.zeros((0,3))
print(f"Projected: {np.sum(~np.isnan(pts3d[:,0]))} / {len(pts3d)} (misses={miss})")


Xg, Yg = np.meshgrid(np.linspace(x_min, x_max, 220),
                     np.linspace(y_min, y_max, 220))
Zg = z_krylatskoe_normal(Xg, Yg, blend=BLEND)

fig = plt.figure(figsize=(16, 10))
ax = fig.add_subplot(111, projection='3d')
ax.set_box_aspect([2,1,0.35])
ax.plot_surface(Xg, Yg, Zg, cmap='plasma', edgecolor='none', alpha=0.32, antialiased=True)

ok = len(pts3d) and ~np.isnan(pts3d[:,0])
if np.any(ok):
    ax.scatter(pts3d[ok,0], pts3d[ok,1], pts3d[ok,2], s=18, c='red', label='Trajectory on surface')
    ax.plot(pts3d[ok,0], pts3d[ok,1], pts3d[ok,2], c='red', lw=2)


ray_stride = max(1, len(rays)//300)
for C, P in rays[::ray_stride]:
    ax.plot([C[0], P[0]], [C[1], P[1]], [C[2], P[2]], color='k', alpha=0.25, lw=0.8)

right_w, up_w, fwd_w = R_cw_opt[:,0], R_cw_opt[:,1], R_cw_opt[:,2]
ax.scatter(cam_pos_opt[0], cam_pos_opt[1], cam_pos_opt[2], color='blue', s=110, marker='^', label='Camera')
Laxis = 8.0
ax.quiver(*cam_pos_opt, *(right_w*Laxis),   color='r', linewidth=2, label='cam X')
ax.quiver(*cam_pos_opt, *(up_w*Laxis),      color='g', linewidth=2, label='cam Y')
ax.quiver(*cam_pos_opt, *(fwd_w*Laxis),     color='b', linewidth=2, label='cam Z (forward)')

ax.set_title('Ray tracing: пересечение лучей с поверхностью трека')
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
ax.legend(); ax.grid(True)
ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max); ax.set_zlim(0, 40)
ax.view_init(elev=20, azim=-120)
plt.tight_layout(); plt.savefig('trajectory_3d_on_surface.png', dpi=300, bbox_inches='tight'); plt.show()


if len(pts3d):
    out_csv = 'track_3d_on_surface.csv'
    np.savetxt(out_csv, np.column_stack((raw[:,0], pts3d)),
               delimiter=',', header='time,x,y,z', comments='', fmt='%.6f')
    print(f"Saved -> {out_csv}")
