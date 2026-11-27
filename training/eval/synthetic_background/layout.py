"""Seeded indoor layouts for the static-background diagnostic (NumPy only).

One layout per seed is shared by every texture/baseline variant of that seed.
Footprints are oriented rectangles on the floor; models face -Y at yaw 0, so a
model with yaw = atan2(n_x, -n_y) faces the inward wall normal n.
"""
import numpy as np
from catalog import CONTEXT, FLOORS, HIDDEN, SUPPORTS, WALLS

LARGE_SCALE = 1.35        # object_large / object
HAND_Z = 1.02             # carrier grip height; box bottom sits 8 cm below it
SPANS = dict(narrow=(20., 30.), wide=(50., 70.))  # max view angle to the target frame, degrees
TRAJECTORIES = ('arc', 'arc_height', 'dolly')


def footprint(centre, size, yaw):
    return dict(c=np.asarray(centre, float)[:2], half=np.asarray(size, float)[:2]/2, yaw=float(yaw))


def _axes(r):
    c, s = np.cos(r['yaw']), np.sin(r['yaw'])
    return np.array([[c, s], [-s, c]])


def corners(r):
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    return r['c'] + (signs*r['half']) @ _axes(r)


def overlaps(a, b, gap=0.):
    """Separating-axis test of two footprints, each grown by gap/2."""
    ca, cb = corners(a), corners(b)
    for axis in np.concatenate([_axes(a), _axes(b)]):
        pa, pb = ca @ axis, cb @ axis
        if pa.max()+gap/2 < pb.min()-gap/2 or pb.max()+gap/2 < pa.min()-gap/2:
            return False
    return True


def distance(r, points):
    """Distance from points [N,2] to a footprint (0 inside)."""
    local = (np.atleast_2d(points) - r['c']) @ _axes(r).T
    return np.linalg.norm(np.maximum(np.abs(local) - r['half'], 0), axis=-1)


def inside_room(r, room, margin=0.):
    c = corners(r)
    return (np.abs(c[:, 0]) <= room[0]/2-margin).all() and (np.abs(c[:, 1]) <= room[1]/2-margin).all()


def walls(room):
    """(point on wall, inward normal, along-wall direction, wall length)."""
    W, D = room[:2]
    return [((0, D/2), (0, -1), (1, 0), W), ((0, -D/2), (0, 1), (1, 0), W),
            ((W/2, 0), (-1, 0), (0, 1), D), ((-W/2, 0), (1, 0), (0, 1), D)]


def facing(normal):
    return float(np.arctan2(normal[0], -normal[1]))


def against_wall(rng, room, size, wall=None, along=None):
    point, normal, direction, length = walls(room)[rng.integers(4) if wall is None else wall]
    room_left = length/2 - size[0]/2 - .05
    if room_left <= 0:
        return None
    u = rng.uniform(-room_left, room_left) if along is None else np.clip(along, -room_left, room_left)
    centre = np.array(point) + u*np.array(direction) + (size[1]/2+.02)*np.array(normal)
    return centre, facing(normal), np.array(normal, float)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def trajectory(target, start, kind, span, frames, sign, rise, dolly_turn):
    """Camera centres; the middle frame is `start`, the farther end is `span` degrees away as seen from target."""
    s = np.linspace(-1, 1, frames)
    rel = start - target
    radius, azimuth = np.hypot(*rel[:2]), np.arctan2(rel[1], rel[0])
    toward = -rel[:2]/radius
    c, d = np.cos(dolly_turn), np.sin(dolly_turn)
    direction = np.array([c*toward[0]-d*toward[1], d*toward[0]+c*toward[1], 0.])

    def path(amount):
        if kind == 'dolly':
            return start + np.outer(s*amount, direction)
        az = azimuth + sign*amount*s
        z = start[2] + (rise*s if kind == 'arc_height' else 0*s)
        return np.stack([target[0]+radius*np.cos(az), target[1]+radius*np.sin(az), z], -1)
    lo, hi = 0., (3*np.linalg.norm(rel) if kind == 'dolly' else np.pi/2)
    for _ in range(60):
        mid = (lo+hi)/2
        p = path(mid)
        worst = max(angle(p[0]-target, rel), angle(p[-1]-target, rel))
        lo, hi = (mid, hi) if worst < span else (lo, mid)
    return path(lo)


def segment_hits_box(origin, point, centre, half, yaw, margin=0.):
    """Whether the segment origin->point passes through the box (shrunk by margin) oriented by yaw."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    o = rot @ (origin-centre)
    d = rot @ (point-centre) - o
    lim = np.asarray(half)-margin
    with np.errstate(divide='ignore', invalid='ignore'):
        t0, t1 = (-lim-o)/d, (lim-o)/d
    inside = np.abs(o) <= lim
    t0 = np.where(d == 0, np.where(inside, -np.inf, np.inf), t0)
    t1 = np.where(d == 0, np.where(inside, np.inf, -np.inf), t1)
    enter, leave = np.minimum(t0, t1).max(), np.maximum(t0, t1).min()
    return bool(enter <= leave and 0 < enter < 1)


def ray_hits_box(origin, points, centre, half, yaw, margin):
    """All segments origin->point pass through the (shrunk) box oriented by yaw."""
    return all(segment_hits_box(origin, p, centre, half, yaw, margin) for p in points)


def carrier_volume(position, heading, box):
    """Conservative box around body and carried box: centre, half sizes (along, lateral, up)."""
    back, front = .38+.25, box[0]/2
    centre = np.array([*(np.asarray(position) + heading*(front-back)/2), .975])
    return centre, np.array([(front+back)/2, max(box[1]/2, .3)+.05, .975])


def stratified(pool, seed, salt):
    """Consecutive seeds take distinct pool entries (a fixed permutation), so few seeds still differ."""
    return pool[np.random.default_rng(salt).permutation(len(pool))[seed % len(pool)]]


def sample_layout(seed, frames, catalog, tries=4000):
    rng = np.random.default_rng([seed, 2027])
    # Models: footprints measured after import (measure_assets.py); textures: physical tile size.
    dims = {k: np.array(v.get('measured_m', v.get('dimensions_m'))) for k, v in catalog.items() if 'dimensions_m' in v}
    tops = {k: v['top_m'] for k, v in catalog.items() if 'top_m' in v}  # measured flat top of supports
    assigned = {k: stratified(pool, seed, salt) for salt, (k, pool) in
                enumerate(dict(floor=FLOORS, wall=WALLS, support=SUPPORTS, hidden=HIDDEN,
                                                     trajectory=TRAJECTORIES).items())}
    fallbacks = [assigned, dict(assigned, support=None), dict(assigned, support=None, hidden=None)]
    for attempt in range(tries):
        # If the assigned pair cannot satisfy the constraints, first free the support, then the object.
        layout = _attempt(rng, frames, dims, tops, fallbacks[3*attempt//tries])
        if layout is not None:
            layout['seed'] = seed
            return layout
    raise ValueError(f'No valid layout for seed {seed}')


def _attempt(rng, frames, dims, tops, assigned):
    room = np.array([rng.uniform(6, 9), rng.uniform(6, 9), rng.uniform(2.7, 3.3)])
    # Support furniture and the hidden object on its top.
    support = assigned['support'] or SUPPORTS[rng.integers(len(SUPPORTS))]
    sd = dims[support]
    if rng.random() < .5:
        placed = against_wall(rng, room, sd)
        if placed is None:
            return None
        centre, yaw, front = placed
    else:
        centre = rng.uniform(-1, 1, 2) * (room[:2]/2 - 1.5)
        yaw = rng.uniform(-np.pi, np.pi)
        front = None
    support_fp = footprint(centre, sd, yaw)
    if not inside_room(support_fp, room, .02):
        return None
    hidden = assigned['hidden'] or HIDDEN[rng.integers(len(HIDDEN))]
    hd = dims[hidden]
    scale = np.clip(rng.uniform(.30, .50)/hd[2], .8, 1.6)
    radius = .5*np.hypot(*hd[:2])*scale*LARGE_SCALE
    room_on_top = sd[:2]/2 - radius - .03
    if (room_on_top <= 0).any():
        return None
    offset = rng.uniform(-1, 1, 2)*room_on_top*.8
    obj = support_fp['c'] + offset @ _axes(support_fp)
    top = tops.get(support, sd[2])
    target = np.array([*obj, top + .5*hd[2]*scale])
    # Target-frame camera, in front of a wall-mounted support.
    base = np.arctan2(front[1], front[0]) if front is not None else rng.uniform(-np.pi, np.pi)
    azimuth = base + np.radians(rng.uniform(-40, 40))
    distance_h = rng.uniform(2.5, 4.5)
    start = np.array([obj[0]+distance_h*np.cos(azimuth), obj[1]+distance_h*np.sin(azimuth),
                      rng.uniform(1.2, 1.75)])
    kind = assigned['trajectory']
    sign, u = rng.choice([-1, 1]), rng.random()
    rise = rng.choice([-1, 1])*rng.uniform(.2, .5)
    turn = rng.choice([-1, 1])*np.radians(rng.uniform(30, 60))
    cameras = {}
    for variant, (lo, hi) in SPANS.items():
        path = trajectory(target, start, kind, lo+(hi-lo)*u, frames, sign, rise, turn)
        if (np.abs(path[:, :2]) > room[:2]/2-.4).any() or path[:, 2].min() < .8 or path[:, 2].max() > room[2]-.25:
            return None
        if np.linalg.norm(path[:, :2]-obj, axis=1).min() < 1.5:
            return None
        cameras[variant] = path
    # Walking path crossing the target-frame line of sight.
    sight = (obj - start[:2]) / distance_h
    fraction = rng.uniform(.4, .65)
    if fraction*distance_h < 1.3:
        return None
    crossing = start[:2] + fraction*distance_h*sight
    perp = np.array([-sight[1], sight[0]]) * rng.choice([-1, 1])
    beta = np.radians(rng.uniform(-25, 25))
    heading = np.array([np.cos(beta)*perp[0]-np.sin(beta)*perp[1], np.sin(beta)*perp[0]+np.cos(beta)*perp[1]])
    steps = np.linspace(-.5, .5, frames)*rng.uniform(2.8, 4.2) + rng.uniform(-.08, .08)
    path = crossing + np.outer(steps, heading)
    body = np.concatenate([path, path-.38*heading])
    if (np.abs(body) > room[:2]/2-.6).any():
        return None
    box = np.array([rng.uniform(.5, .7), rng.uniform(.5, .62), rng.uniform(.55, .8)])
    yaw_walk = float(np.arctan2(heading[1], heading[0]))
    box_centre = np.array([*path[frames//2], HAND_Z-.08+box[2]/2])
    corners3 = [np.array([obj[0]+dx, obj[1]+dy, z]) for dx in (-radius, radius) for dy in (-radius, radius)
                for z in (top, top+hd[2]*scale*LARGE_SCALE)]
    if not ray_hits_box(start, corners3, box_centre, box/2, yaw_walk, .03):
        return None
    # Sources must see the object past the walker in at least half of the frames.
    probes = [np.array([*obj, top+.5*hd[2]*scale]), np.array([*obj, top+hd[2]*scale])]
    for cams in cameras.values():
        clear = 0
        for i in range(frames):
            if i == frames//2:
                continue
            centre, half = carrier_volume(path[i], heading, box)
            clear += not any(segment_hits_box(cams[i], p, centre, half, yaw_walk) for p in probes)
        if clear < (frames-1)//2:
            return None
    # Keep cameras, the walking corridor and the lines of sight free of furniture.
    all_cams = np.concatenate(list(cameras.values()))
    sight_pts = np.concatenate([c[:2] + np.outer(np.linspace(0, 1, 12), obj-c[:2]) *
                                np.clip(1-.6/np.linalg.norm(obj-c[:2]), 0, 1) for c in all_cams])
    walk = np.linspace(path[0]-.6*heading, path[-1]+.4*heading, 40)
    zones = [(all_cams[:, :2], .5), (walk, .55), (sight_pts, .25)]

    def free(fp, zones=zones):
        return all((distance(fp, pts) > r).all() for pts, r in zones)
    if not free(support_fp, zones[:2]):  # sight lines end on the support itself
        return None
    def in_view(c):  # within the target camera's horizontal field of view (58 deg)
        v = np.asarray(c) - start[:2]
        return np.linalg.norm(v) > 1. and angle(np.append(v, 0), np.append(obj-start[:2], 0)) < 24
    items = []
    for _ in range(rng.integers(7, 13)):
        kind_c = rng.choice(['wall', 'free', 'plant'], p=[.45, .4, .15])
        model = CONTEXT[kind_c][rng.integers(len(CONTEXT[kind_c]))]
        md = dims[model]
        want_view = rng.random() < .6  # most items furnish what the cameras actually see
        for _ in range(80):
            if kind_c == 'free':
                c = rng.uniform(-1, 1, 2)*(room[:2]/2 - .4)
                y = float(np.arctan2(-c[1], -c[0]) + np.pi/2 + rng.uniform(-1, 1))  # roughly faces the room centre
            else:
                along = None if kind_c == 'wall' else rng.choice([-1, 1])*1e3  # plants prefer corners
                placed = against_wall(rng, room, md, along=along)
                if placed is None:
                    continue
                c, y, _n = placed
            fp = footprint(c, md, y)
            if want_view and not in_view(c):
                continue
            if (inside_room(fp, room, .01) and free(fp) and not overlaps(fp, support_fp, .25)
                    and not any(overlaps(fp, footprint(i['position'], dims[i['model']], i['yaw']), .15) for i in items)):
                items.append(dict(model=model, kind=kind_c, position=[*c, 0.], yaw=y))
                break
    if len(items) < 6:
        return None
    # Wall decorations above any wall furniture they overlap.
    decor = []
    for _ in range(rng.integers(1, 4)):
        model = CONTEXT['decor'][rng.integers(len(CONTEXT['decor']))]
        md = dims[model]
        for _ in range(30):
            w = rng.integers(4)
            placed = against_wall(rng, room, md, wall=w)
            if placed is None:
                continue
            c, y, _n = placed
            z = rng.uniform(1.4, 1.8)
            fp = footprint(c, md, y)
            below = [i for i in items if i['kind'] != 'free' and
                     overlaps(fp, footprint(i['position'], dims[i['model']], i['yaw']), .05)]
            if (z - md[2]/2 < max([dims[i['model']][2] for i in below], default=0) + .05 or z + md[2]/2 > room[2]-.1
                    or any(overlaps(fp, footprint(d['position'], dims[d['model']], d['yaw']), .1) for d in decor)):
                continue
            decor.append(dict(model=model, kind='decor', position=[*c, z-md[2]/2], yaw=y))
            break
    lights = [[*(rng.uniform(-.35, .35, 2)*room[:2]), room[2]-.02] for _ in range(rng.integers(2, 5))]
    energy = float(rng.uniform(.8, 1.2) * 700 * room[0]*room[1]/80 / len(lights))
    return dict(
        room=room.tolist(), floor=assigned['floor'], wall=assigned['wall'],
        support=dict(model=support, position=[*support_fp['c'], 0.], yaw=float(yaw), top=float(top)),
        hidden=dict(model=hidden, position=[*obj, float(top)], yaw=float(rng.uniform(-np.pi, np.pi)), scale=float(scale)),
        look_at=target.tolist(), trajectory=kind, cameras={k: v.tolist() for k, v in cameras.items()},
        span_deg={k: lo+(hi-lo)*u for k, (lo, hi) in SPANS.items()},
        walk=dict(path=path.tolist(), yaw=yaw_walk, box=box.tolist(), phase=int(rng.integers(0, 47))),
        furniture=items+decor, lights=lights, light_energy=energy,
        # Soft fixed fill from behind the target-frame camera, so surfaces facing away from the
        # ceiling lights are not black under direct-only lighting.
        fill_light=[*(start[:2] - .6*sight), min(start[2]+.6, room[2]-.3)])
