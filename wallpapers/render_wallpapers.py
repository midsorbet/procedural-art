#!/usr/bin/env python3
"""Render real terrain as a native-pixel Bayer print with a separate survey plate.

From the checkout:
    work/.venv/bin/python wallpapers/render_wallpapers.py --location lake-isabelle \\
        --scale-style v3 --palette scroll-jade --scroll-frame --size 2560x1440 \\
        --out work/lake_isabelle_2560x1440_scroll_jade.png
"""
import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK = REPO_ROOT / 'work'
CACHE = WORK / '.cache'
(CACHE / 'tmp').mkdir(parents=True, exist_ok=True)
os.environ.update(MPLCONFIGDIR=str(CACHE / 'matplotlib'), XDG_CACHE_HOME=str(CACHE),
                  TMPDIR=str(CACHE / 'tmp'))
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT / 'skills/procedural-terrain-art/scripts'))

import dem
import terrain_art as ta
import matplotlib
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import LineCollection
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Place:
    name: str
    elevation: int | None
    peak: tuple[float, float]
    view: tuple[float, float]
    extent: float
    base: float | None
    zoom: float
    center: float
    # terrain() searches a 3 km square. A search origin need not be the labelled summit.
    search: tuple[float, float] | None = None
    camh: float = 3.8
    lake: tuple[float, float] | None = None
    near_fraction: float | None = None
    relief: float = 1.0
    foreground_lake: tuple[float, float] | None = None
    # Published degree-minute copy, independent of the DEM's snapped summit.
    map_coords: str | None = None


PLACES = {
    'everest': Place('Mount Everest', 8849, (27.98806, 86.92521), (27.9958, 86.82844),
                     18, None, 1.88, 0.445, map_coords="27°59'N 86°55'E"),
    # Center the search 1 km west to exclude the higher shoulder of Mt Blue Sky.
    'bierstadt': Place('Mount Bierstadt', 4287, (39.5826, -105.6689), (39.595, -105.76),
                       14, 3300, 3.0, 0.565, (39.5826, -105.68055), map_coords="39°35'N 105°40'W"),
    'frozen-lake': Place('Chiefs Head Peak', 4138, (40.2497, -105.6417),
                         (40.275, -105.612), 10, 3250, 4.12, 0.18, (40.2565, -105.6495),
                         map_coords="40°15'N 105°39'W"),
    'lake-isabelle': Place('Apache Peak', 4097, (40.0584, -105.6511), (40.0783, -105.5725),
                           10, 3130, 2.85, 0.475, map_coords="40°03'N 105°39'W"),
}

# The close viewpoints look across the lake, not straight at the summit. Retain
# the original long views and lighting for the two classic palettes.
LAKE_VIEWS = {
    'lake-isabelle': replace(PLACES['lake-isabelle'], lake=(40.06901, -105.61947),
                             view=(40.07581, -105.60049), extent=7.8, base=3075,
                             zoom=0.80, center=0.5, camh=1.92),
    'frozen-lake': replace(PLACES['frozen-lake'], lake=(40.25778, -105.64264),
                           view=(40.26034, -105.63838), extent=4, base=3330,
                           zoom=0.241, center=0.5, camh=2.16),
}

# The wide lens sits at the geographic eye, not at Scene's distant reference
# camera. near_fraction is the foreground cut along the approach to the lake
# (or the summit in the Khumbu), not a crop of the projected image.
WIDE_VIEWS = {
    'lake-isabelle': replace(LAKE_VIEWS['lake-isabelle'], view=(40.081, -105.546),
                             extent=18, base=2510, zoom=1.61, center=0.455, camh=2.72,
                             # Keep Long Lake above the lower dissolve at the new skyline.
                             near_fraction=0.455, relief=1.10, foreground_lake=(40.07387, -105.59080)),
    'frozen-lake': replace(LAKE_VIEWS['frozen-lake'], view=(40.307, -105.629),
                           extent=17.5, base=3010, zoom=1.56, center=0.549, camh=3.04,
                           near_fraction=0.56, relief=1.42),
    'everest': replace(PLACES['everest'], view=(28.028, 86.781), extent=25, base=3900,
                       zoom=1.50, center=0.34, camh=2.60, near_fraction=0.50, relief=1.15),
}


@dataclass(frozen=True)
class Palette:
    bg: str
    dither_primary: str
    dither_secondary: str
    line: str
    water: str
    accent: str
    celestial: str
    is_dark: bool
    paper_grain: bool


CLASSIC = ('day', 'night')
PALETTES = {
    'day': Palette('#F4F1EA', '#32383D', '#8F9896', '#252A2E',
                   '#2D6F68', '#2D6F68', '#D97A5C', False, False),
    'night': Palette('#0D1013', '#8E9BA5', '#2D363E', '#B9C6CF',
                     '#5FA99F', '#5FA99F', '#8E9BA5', True, False),
    'scroll-jade': Palette('#F2EBDC', '#1A3542', '#3E7E78', '#152832',
                           '#2A7B88', '#C94A32', '#D97A5C', False, True),
    'paper-map': Palette('#F6F2E6', '#173B35', '#4C7C73', '#132D28',
                         '#2C6B8A', '#C96B3B', '#D88A56', False, True),
    'scroll-indigo': Palette('#F3ECE0', '#1A2E5A', '#5A74A3', '#132245',
                             '#2D618C', '#C6412B', '#D46A52', False, True),
    'cyber-cobalt': Palette('#060910', '#2CA8CC', '#16468A', '#5ECAE6',
                            '#4DD2D8', '#5AC8E0', '#3A9BC2', True, False),
    'phosphor-jade': Palette('#060A08', '#28B87E', '#11573D', '#5FD4A4',
                             '#35BDA8', '#D1C073', '#B5A763', True, False),
    'retro-magenta': Palette('#080509', '#FF335F', '#8F173B', '#FF7A96',
                             '#78D5FF', '#FF6B8B', '#E84870', True, False),
    'solar-amber': Palette('#070605', '#FF7A14', '#9E3408', '#FFB057',
                           '#5CC4D6', '#FFD07A', '#FF9633', True, False),
}


def sample_lake(t, data, seed):
    """Flood only the seed's flat DEM component, then inverse-map its footprint."""
    elev, lats, lons = data
    i, j = np.argmin(abs(lats - seed[0])), np.argmin(abs(lons - seed[1]))
    # A 1.9 km window comfortably contains either lake at the cached sample pitch.
    rows, cols = slice(i - 64, i + 65), slice(j - 64, j + 65)
    z, lat, lon = elev[rows, cols], lats[rows], lons[cols]
    level = float(np.median(z[63:66, 63:66]))
    band = np.abs(z - level) <= 2.5
    flat = band & (np.hypot(*np.gradient(z)) <= 0.6)
    labels, _ = ndi.label(flat)
    label = labels[64, 64]
    if not label:
        raise ValueError(f'no flat DEM surface at lake seed {seed}')
    lake = ndi.binary_closing(labels == label) & band

    # Invert terrain()'s exact rotated basis, including the refined summit and
    # any yaw. Only resample the small rectangle intersecting the lake.
    y, x = np.nonzero(lake)
    u, v = t.to_uv((lat[y], lon[x]))

    def window(grid, values):
        start, end = np.searchsorted(grid, [values.min(), values.max()])
        pad = 1 + math.ceil(0.025 / (t.k * (grid[1] - grid[0])))
        return slice(max(0, start - pad), end + pad)

    rows, cols = window(t.vs, v), window(t.us, u)
    lat0, lon0 = t.summit
    basis = np.array([t.to_uv((lat0 + 1, lon0)), t.to_uv((lat0, lon0 + 1))])
    (a, b), (c, d) = np.linalg.inv(basis.T)
    u, v = t.us[None, cols], t.vs[rows, None]
    ii = np.interp(lat0 + a * u + b * v, lat[::-1], np.arange(len(lat))[::-1])
    jj = (lon0 + c * u + d * v - lon[0]) / (lon[1] - lon[0])
    if t.water is None:
        t.water = np.zeros(t.h.shape, dtype=np.float32)
    ndi.map_coordinates(lake.astype(np.float32), [ii, jj], order=1, output=t.water[rows, cols])
    return level


def basin_camera(t, place):
    """Move the whole terrain (including its georeference) relative to Scene's fixed eye."""
    uv = t.to_uv
    eye_u, eye_v = uv(place.view)
    distance = math.dist(uv(place.lake or t.summit), (eye_u, eye_v))
    start = np.searchsorted(t.vs, eye_v + (place.near_fraction or 0.485) * distance)
    dv = eye_v - ta.ZCAM
    t.us = t.us - eye_u
    t.vs = t.vs[start:] - dv
    t.h = t.h[start:]
    if t.water is not None:
        t.water = t.water[start:]

    def to_uv(point):
        u, v = uv(point)
        return u - eye_u, v - dv

    t.to_uv = to_uv


def terrain_for(args):
    key = args.location
    if key is None:
        key = next((k for k, place in PLACES.items() if args.peak == place.peak), None)
    place = PLACES.get(key)
    if place is None or (args.peak is not None and args.peak != place.peak):
        key = 'custom_%.6f_%.6f' % args.peak
        place = Place('DEM summit', None, args.peak, args.view or place.view, 16, None, 1.6, 0.5)
    elif args.scale_style == 'v3' and key in WIDE_VIEWS:
        place = WIDE_VIEWS[key]
    elif args.palette not in CLASSIC and key in LAKE_VIEWS:
        place = LAKE_VIEWS[key]
    if args.view:
        place = replace(place, view=args.view)
    path = WORK / 'dems' / f'{key}.npz'
    extent = args.extent or place.extent
    radius = max(24, 1.45 * extent)
    # A larger fetch must not replace a V2 DEM: even a change in the tile
    # bounds affects the engine's regional height normalization.
    coverage = dem.dem_coverage_km(path, *place.peak) if path.exists() else 0
    if args.scale_style == 'v3' and coverage < radius * 0.98:
        path = path.with_stem(f'{key}-wide')
        coverage = dem.dem_coverage_km(path, *place.peak) if path.exists() else 0
    if coverage < radius * 0.98:
        dem.fetch_dem(*place.peak, radius, str(path), zoom_level=13,
                      max_tiles=400 if args.scale_style == 'v3' else 260)
        coverage = dem.dem_coverage_km(path, *place.peak)
    data = dem.load_dem(path)
    wide = place.near_fraction is not None
    if place.lake and not wide:
        lat, lon = place.lake
        east = (lon - place.view[1]) * 111.32 * math.cos(math.radians(lat))
        north = (lat - place.view[0]) * 110.57
        facing = math.degrees(math.atan2(east, north))
        direction = dict(facing=facing)
    else:
        direction = dict(view_from=place.view)
    # Classify wide views separately: the engine's additional massif blur
    # grows with extent, rounding the very couloirs we want to engrave.
    grid = (dict(NX=2688, NZ=1920, smooth=1.0, shape_aware=False) if wide else
            dict(NX=2000, NZ=1536 if place.lake else 920))
    t = ta.terrain(data, place.search or place.peak, **direction, **grid, water=False,
                   yaw=args.yaw, extent_km=extent, base_m=place.base)
    if wide:
        axis = ta.bearing_to_vec(bearing(place.view, t.summit) - args.yaw)
        t.shape = ta.analyse_shape(data, t.summit, t.peak_m, axis, coverage)
    if place.lake:
        t.lake_m = sample_lake(t, data, place.lake)
        if place.foreground_lake:
            t.foreground_m = sample_lake(t, data, place.foreground_lake)
    if place.lake or wide:
        basin_camera(t, place)
    else:
        ta.lighting(t, light=(-0.94, -0.40, 0.30))
    # Physical slopes keep the raking light independent of the basin crop's
    # vertical exaggeration. The long views retain the original normalized light.
    gv, gu = np.gradient(t.h, t.vs[1] - t.vs[0], t.us[1] - t.us[0])
    slope = np.hypot(gu, gv) / (t.k * t.hs)
    normal = np.hypot(1, slope)
    t.slope = slope / normal
    if place.lake or wide:
        if wide:
            az = math.radians(12 if key == 'frozen-lake' else 24)
        else:
            az = math.radians(38 if key == 'frozen-lake' else 16)
        side = (math.cos(az) * gu + math.sin(az) * gv) / (t.k * t.hs)
        light = (side + 0.22) / (normal * math.hypot(1, 0.22))
        if wide:
            # A soft terminator and weak valley bounce preserve differences
            # between adjacent rock faces even on the unlit side of a crest.
            front = gv / (normal * t.k * t.hs)
            t.shade = 0.435 * (light + np.hypot(light, 0.18)) + 0.105 * front
        else:
            t.shade = np.clip(light, 0, 1)
    return place, path, t


def frame(t, place, args):
    # Measure the actual silhouette and front edge, not an assumed 3:1 summit height.
    w, h = (math.ceil(n / args.pixel_size) for n in args.size)
    aspect = w / h
    locked = args.mode == 'lockscreen'
    wide = place.near_fraction is not None
    # The lens depends on the eye, but the sky and margin proportions apply
    # to every V3 scene, including the long-view Bierstadt panorama.
    focal = 1800 if wide else 4500
    grand = args.scale_style == 'v3'
    if grand:
        if locked:
            top, span = 0.60, 0.29
        elif aspect < 1:
            top, span = 0.60, 0.28
        else:
            top, span = 0.555, 0.34
    else:
        top = 0.555 if locked else (0.50 if aspect < 1 else 0.445)
        span = 0.355 if locked else (0.50 if aspect < 1 else 0.535)
    default_zoom = place.zoom * np.clip(((16 / 9) / aspect) ** 0.62, 0.82, 2.2)
    zoom = args.zoom or default_zoom
    cam = dict(W=w, H=h, align='center', cx=650 + 3000 * place.center + args.pan_x,
               fx=focal * zoom, camh=place.camh if args.camh is None else args.camh)
    probe = ta.Scene(t, **cam)
    valid = np.isfinite(probe.silhouette) & np.isfinite(probe.Y[0])
    if not valid.any():
        raise ValueError('the camera is outside the terrain; reduce --pan-x or increase --zoom')
    crest = float(probe.silhouette[valid].min())
    floor = float(np.percentile(probe.Y[0, valid], 76 if wide else 60))
    scale = span * h / max(floor - crest, 1) * (args.relief or place.relief) * zoom / default_zoom
    hy = top * h / probe.s - probe.oy - (crest / probe.s - probe.hy) * scale + args.pan_y
    sc = ta.Scene(t, **cam, hy=hy, fy=10200 * scale)
    sc.zoom = zoom
    if wide:
        sc.nf = min(sc.nf, 0.26 * (sc.v0 - ta.ZCAM))
    elif place.lake:
        # Scene's long-view fade otherwise extends all the way across the lake.
        sc.nf = min(sc.nf, 0.46 * (sc.v0 - ta.ZCAM))
    framed = args.scroll_frame and PALETTES[args.palette].paper_grain and not locked
    sc.margin = 0.04 * min(w, h) / w if framed else 0
    if grand:
        sc.side_fade = 0.14 if aspect < 1 else 0.19
        sc.bottom, sc.skirt = 0.925, 0.112
    else:
        sc.side_fade = 0.105 if aspect < 1 else 0.16
        sc.bottom, sc.skirt = (0.92, 0.155) if locked else (0.967, 0.255)
    sc.thin_dense = t.shape.get('shield', 0)
    return sc


def smooth(x):
    p = np.clip(x, 0, 1)
    return p * p * (3 - 2 * p)


def envelope(sc, x, y):
    """Screen-space falloff shared by the two plates, in dither-cell coordinates."""
    u = (x + 0.5) / sc.W
    v = (y + 0.5) / sc.H
    side = smooth((np.minimum(u, 1 - u) - sc.margin) / sc.side_fade)
    bottom = sc.bottom - 0.075 * (2 * u - 1) ** 2
    return side * smooth((bottom - v) / sc.skirt) * smooth(v / 0.045)


def bayer8():
    ranks = np.zeros((1, 1), dtype=np.float32)
    for _ in range(3):
        a = 4 * ranks
        ranks = np.block([[a, a + 2], [a + 3, a + 1]])
    return (ranks + 0.5) / 64


BAYER = bayer8()


def paper_ground(image, bg):
    """Texture only index zero of the native-sized indexed print."""
    w, h = image.size
    rng = np.random.default_rng(1843)
    cloud = ta.fbm((max(8, h // 6), max(8, w // 6)), octaves=5, persistence=0.72, seed=36)
    noise = rng.standard_normal((h, w), dtype=np.float32)
    noise *= 0.88
    noise += 1.75 * ndi.gaussian_filter1d(noise, 2.2, axis=1)
    noise += np.asarray(Image.fromarray(cloud.astype('f')).resize((w, h), Image.Resampling.BILINEAR))
    noise[::6] -= 0.7
    # Keep the five flat ink indices. Indices 5..13 are the nine paper shades.
    ground = (np.rint(np.clip(noise, -4, 4)) + 9).astype(np.uint8)
    flat = np.asarray(image)
    np.copyto(ground, flat, where=flat != 0)
    paper = Image.fromarray(ground)
    paper.putpalette(image.getpalette()[:15] +
                     [c + delta for delta in range(-4, 5) for c in ImageColor.getrgb(bg)])
    return paper.convert('RGB')


def print_plate(sc, args, colors):
    t = sc.t
    fields = dict(h=t.h, shade=t.shade, slope=t.slope)
    if t.water is not None:
        fields['water'] = t.water
    g = sc.gbuffer(fields)
    x, y = np.arange(sc.W)[None, :], np.arange(sc.H)[:, None]
    fade = envelope(sc, x, y) * g['edge'] * smooth(g['h'] / 1.75)
    if 'water' in g:
        fade *= 1 - g['water']
    fine = args.scale_style == 'v3'
    sh = g['shade']
    if fine:
        # Smooth lighting, never the final pixels. Retain a broad diffuse
        # shoulder in shadow and less contrast on the more distant ridges.
        sh = ndi.gaussian_filter(sh, 0.72)
        summit_v = t.to_uv(t.summit)[1]
        distance = sc.vs[g['row']] - summit_v
        fade *= 1 - 0.38 * smooth(distance / (summit_v - ta.ZCAM))
    contrast = sh - ndi.gaussian_filter(sh, max(1.0, sc.H / 180))
    ridge = smooth(1 - (y - sc.silhouette) / (0.023 * sc.H))
    steep = smooth(g['slope'] / 0.8)
    retro = colors.is_dark and args.palette not in CLASSIC
    if fine:
        facets = sh + 0.52 * contrast
        if colors.is_dark:
            tone = (0.49 + 0.25 * steep) * smooth((facets - 0.035) / 0.81) ** 0.86
            tone += 0.065 * steep + 0.12 * ridge
        else:
            tone = (0.47 + 0.25 * steep) * smooth((0.61 - facets) / 0.68) ** 1.13
            tone += 0.045 * steep + 0.095 * ridge
    elif retro:
        light = smooth((sh + 0.6 * contrast - 0.025) / 0.58) ** 0.61
        tone = light * (0.68 + 0.24 * steep) + 0.20 * ridge
    elif colors.is_dark:
        light = smooth((sh + 0.40 * contrast - 0.055) / 0.73) ** 0.74
        tone = light * (0.56 + 0.24 * steep) + 0.13 * ridge
    else:
        dark = smooth((0.64 - sh - 0.40 * contrast) / 0.64) ** 0.73
        tone = dark * (0.30 + 0.47 * steep) + 0.09 * ridge
    density = np.clip(tone * fade, 0, 0.82 if retro and not fine else 0.78)
    threshold = BAYER[y % 8, x % 8]
    hit = g['mask'] & (density > threshold)
    if hasattr(t, 'lake_m'):
        g['lake'] = g['water'] >= 0.5
        hit &= ~g['lake']
    plate = hit.astype(np.uint8)
    if args.dither_levels == 2:
        # One rank per cell: changing ink strength never changes the set of occupied cells.
        primary = density * (0.14 + 0.80 * smooth(density / 0.50))
        plate[hit & (threshold >= primary)] = 2
    if fine and 'lake' in g:
        # Break the glints into short, low-density runs. A second, much
        # paler ink carries the water plane without solid horizontal bars.
        iy, ix = np.nonzero(g['lake'])
        surface = envelope(sc, ix, iy) * g['edge'][iy, ix]
        g['lake'][iy, ix] = surface > 0
        ripple = np.sin(1.79 * iy + 0.08 * ix) * np.sin(0.21 * ix - 0.32 * iy)
        rank = BAYER[(iy + ix // 17) % 8, (ix + iy // 3) % 8]
        plate[iy, ix] = np.where(rank < surface * (0.09 + 0.06 * ripple), 3,
                                 np.where(rank < 0.75 * surface, 4, 0))
    elif 'lake' in g:
        # Change phase and streak length by row. Sampling the same Bayer column
        # at every x on every bright row otherwise produces vertical pickets.
        iy, ix = np.nonzero(g['lake'])
        bands = np.array([0.56, 0.26, 0.39, 0.08, 0.54, 0.18, 0.32, 0.05])
        run = (ix + iy ** 2 % 23) // (2 + iy % 4)
        rank = BAYER[(iy + run // 4) % 8, (run + iy * 3) % 8]
        plate[iy, ix] = np.where(rank < bands[iy % 8], 3, 4)
    def water_ink(strength):
        return [round(b + strength * (c - b)) for b, c in
                zip(ImageColor.getrgb(colors.bg), ImageColor.getrgb(colors.water))]

    image = Image.fromarray(plate)
    image.putpalette([v for c in (colors.bg, colors.dither_primary, colors.dither_secondary)
                      for v in ImageColor.getrgb(c)] + water_ink(0.62 if fine else 1)
                     + water_ink(0.065 if fine else 0.20))
    p = args.pixel_size
    if p != 1:
        image = image.resize((sc.W * p, sc.H * p), Image.Resampling.NEAREST)
        if image.size != args.size:
            image = image.crop((0, 0, *args.size))
    return (paper_ground(image, colors.bg) if colors.paper_grain else image.convert('RGB')), g, hit


def survey_plate(image, sc, g, args, colors):
    """Rasterise only the linework with Agg. The underlying 1:1 dither never enters Agg."""
    t, p = sc.t, args.pixel_size
    w, h = image.size
    fine = args.scale_style == 'v3'
    width = np.clip(min(w, 1.8 * h) / 2560, 0.65, 1.05)
    canvas = RendererAgg(w, h, 72)  # 1 point == 1 output pixel
    transform = Affine2D().scale(p, -p).translate(p / 2, h - p / 2)

    def ink(color, alpha):
        rgba = np.empty((len(alpha), 4))
        rgba[:, :3] = ta.hexrgb(color)
        rgba[:, 3] = np.clip(alpha, 0, 1)
        return rgba

    def stroke(segments, rgba, weight):
        if not len(segments):
            return
        LineCollection(segments, colors=rgba, linewidths=weight, capstyle='round',
                       transform=transform, antialiaseds=True).draw(canvas)

    def opacity(c):
        i, x = c['i'], c['px']
        y = sc.Y[i]
        shade = sc.sample(t.shade, i, x)
        facing = shade if colors.is_dark else 1 - shade
        height = smooth(sc.sample(t.h, i, x) / 2.0)
        fade = envelope(sc, x, y) * sc.edge_fade(c['u'], c['v'])
        if fine:
            slope = sc.sample(t.slope, i, x)
            return fade * height * (0.23 + 0.15 * slope + 0.10 * facing) * (1 - 0.25 * c['depth'])
        return fade * height * (0.22 + 0.20 * facing) * (1 - 0.28 * c['depth'])

    segs, inks, weights = sc.ridgelines(args.line_spacing, opacity,
        lambda c: width * ((0.83 if fine else 0.92) - 0.21 * c['depth']) / sc.s,
        ta.hexrgb(colors.line), min_alpha=0.012)
    for segments, rgba, weight in zip(segs, inks, weights):
        stroke(segments, rgba, weight)

    x = np.arange(sc.W)
    y = sc.silhouette
    row = sc.Y.argmin(axis=0)
    a = envelope(sc, x, y) * sc.edge_fade(sc.u_at(row, x), sc.vs[row])
    pts = np.column_stack((x, y))
    keep = np.isfinite(y[:-1]) & np.isfinite(y[1:]) & (a[:-1] > 0)
    stroke(np.stack([pts[:-1], pts[1:]], axis=1)[keep],
           ink(colors.line, 0.79 * a[:-1][keep]), 1.06 * width)
    if t.water is not None:
        for segments, fade, _ in ta.iso_lines(sc, t.water, [0.5]):
            fade *= envelope(sc, *segments[:, 0].T)
            alpha, weight = (0.85, width) if 'lake' in g else (0.48, 0.8 * width)
            if fine:
                alpha, weight = 0.62, 0.80 * width
            stroke(segments, ink(colors.water, alpha * fade), weight)
        if fine:
            waves, fade, _ = ta.wave_marks(sc, g, density=0.85, min_len=4, max_len=16)
        else:
            waves, fade, _ = ta.wave_marks(sc, g, density=1.45 if 'lake' in g else 0.85)
        fade *= envelope(sc, *waves[:, 0].T)
        stroke(waves, ink(colors.water, (0.39 if fine else 0.52) * fade), (0.60 if fine else 0.72) * width)
    overlay = Image.fromarray(np.asarray(canvas.buffer_rgba()))
    image.paste(overlay, mask=overlay.getchannel('A'))


# Yale Bright Star Catalogue, 5th ed. (Hoffleit & Warren), HEASARC BSC5P:
# https://heasarc.gsfc.nasa.gov/W3Browse/star-catalog/bsc5p.html
# J2000: name, RA hours, Dec degrees, V magnitude, brightest first. Include
# the fainter Pleiads and real field stars in place of synthetic sky noise.
STARS = (
    ('Sirius', 6.75247333, -16.7161, -1.46),
    ('Arcturus', 14.26102667, 19.1825, -0.04),
    ('Vega', 18.61564000, 38.7836, 0.03),
    ('Capella', 5.27816667, 45.9981, 0.08),
    ('Rigel', 5.24230667, -8.2017, 0.12),
    ('Procyon', 7.65502667, 5.2250, 0.38),
    ('Betelgeuse', 5.91952667, 7.4069, 0.50),
    ('Altair', 19.84638667, 8.8683, 0.77),
    ('Aldebaran', 4.59866667, 16.5092, 0.85),
    ('Antares', 16.49011333, -26.4319, 0.96),
    ('Pollux', 7.75525333, 28.0261, 1.14),
    ('Deneb', 20.69052667, 45.2803, 1.25),
    ('Regulus', 10.13952667, 11.9672, 1.35),
    ('Adhara', 6.97708000, -28.9722, 1.50),
    ('Shaula', 17.56014000, -37.1039, 1.63),
    ('Bellatrix', 5.41886000, 6.3497, 1.64),
    ('Elnath', 5.43819333, 28.6075, 1.65),
    ('Alnilam', 5.60355333, -1.2019, 1.70),
    ('Alioth', 12.90047333, 55.9597, 1.77),
    ('Dubhe', 11.06214000, 61.7508, 1.79),
    ('Mirfak', 3.40538667, 49.8611, 1.79),
    ('Wezen', 7.13986000, -26.3933, 1.84),
    ('Alkaid', 13.79233333, 49.3133, 1.86),
    ('Sargas', 17.62200000, -42.9978, 1.87),
    ('Menkalinan', 5.99214000, 44.9475, 1.90),
    ('Alhena', 6.62852667, 16.3992, 1.93),
    ('Alphard', 9.45978000, -8.6586, 1.98),
    ('Castor', 7.57666667, 31.8883, 1.98),
    ('Mirzam', 6.37833333, -17.9558, 1.98),
    ('Polaris', 2.53019333, 89.2642, 2.02),
    ('Alnitak', 5.67930667, -1.9428, 2.05),
    ('Alpheratz', 0.13980667, 29.0906, 2.06),
    ('Mirach', 1.16219333, 35.6206, 2.06),
    ('Saiph', 5.79594667, -9.6697, 2.06),
    ('Kochab', 14.84508667, 74.1556, 2.08),
    ('Algol', 3.13614000, 40.9556, 2.12),
    ('Denebola', 11.81766667, 14.5719, 2.14),
    ('Sadr', 20.37047333, 40.2567, 2.20),
    ('Mintaka', 5.53344667, -0.2992, 2.23),
    ('Schedar', 0.67514000, 56.5372, 2.23),
    ('Almach', 2.06500000, 42.3297, 2.26),
    ('Caph', 0.15297333, 59.1497, 2.27),
    ('Mizar', 13.39874667, 54.9253, 2.27),
    ('Dschubba', 16.00555333, -22.6217, 2.32),
    ('Merak', 11.03069333, 56.3825, 2.37),
    ('Enif', 21.73644667, 9.8750, 2.39),
    ('Scheat', 23.06292000, 28.0828, 2.42),
    ('Alderamin', 21.30966667, 62.5856, 2.44),
    ('Phecda', 11.89716667, 53.6947, 2.44),
    ('Aludra', 7.40158667, -29.3031, 2.45),
    ('Aljanah', 20.77019333, 33.9703, 2.46),
    ('Gamma Cas', 0.94514000, 60.7167, 2.47),
    ('Markab', 23.07936000, 15.2053, 2.49),
    ('Zosma', 11.23514000, 20.5236, 2.56),
    ('Arneb', 5.54550000, -17.8222, 2.58),
    ('Algieba', 10.33286000, 19.8417, 2.61),
    ('Acrab', 16.09061333, -19.8056, 2.62),
    ('Mahasim', 5.99536000, 37.2125, 2.62),
    ('Muphrid', 13.91141333, 18.3978, 2.68),
    ('Ruchbah', 1.43028000, 60.2353, 2.68),
    ('Hassaleh', 4.94988667, 33.1661, 2.69),
    ('Lesath', 17.51272000, -37.2958, 2.69),
    ('Izar', 14.74978000, 27.0742, 2.70),
    ('Tarazed', 19.77100000, 10.6133, 2.72),
    ('Hatysa', 5.59055333, -5.9100, 2.77),
    ('Cursa', 5.13083333, -5.0864, 2.79),
    ('Algenib', 0.22061333, 15.1836, 2.83),
    ('Nihal', 5.47074667, -20.7594, 2.84),
    ('Zeta Per', 3.90219333, 31.8836, 2.85),
    ('Alcyone', 3.79142000, 24.1050, 2.87),
    ('Fawaris', 19.74958000, 45.1308, 2.87),
    ('Tejat', 6.38266667, 22.5136, 2.88),
    ('Epsilon Per', 3.96422000, 40.0103, 2.89),
    ('Gomeisa', 7.45250000, 8.2894, 2.90),
    ('Zaurak', 3.96716667, -13.5086, 2.95),
    ('Mebsuta', 6.73219333, 25.1311, 2.98),
    ('Almaaz', 5.03280667, 43.8233, 2.99),
    ('Okab', 19.09016667, 13.8633, 2.99),
    ('Tianguan', 5.62741333, 21.1425, 3.00),
    ('Seginus', 14.53464000, 38.3083, 3.03),
    ('Albireo', 19.51202667, 27.9597, 3.08),
    ('Zeta Hya', 8.92322000, 5.9456, 3.11),
    ('Haedus', 5.10858667, 41.2344, 3.17),
    ('Epsilon Lep', 5.09102667, -22.3711, 3.19),
    ('Tabit', 4.83066667, 6.9614, 3.19),
    ('Errai', 23.65578000, 77.6325, 3.21),
    ('Alfirk', 21.47766667, 70.5608, 3.23),
    ('Sulafat', 18.98238667, 32.6894, 3.24),
    ('Eta Ser', 18.35516667, -2.8989, 3.26),
    ('Propus', 6.24794667, 22.5067, 3.28),
    ('Megrez', 12.25711333, 57.0325, 3.31),
    ('Chertan', 11.23733333, 15.4294, 3.34),
    ('Zeta Cep', 22.18091333, 58.2011, 3.35),
    ('Alzirr', 6.75483333, 12.8956, 3.36),
    ('Eta Ori', 5.40794667, -2.3969, 3.36),
    ('Delta Aql', 19.42497333, 3.1147, 3.36),
    ('Ashlesha', 8.77961333, 6.4189, 3.38),
    ('Segin', 1.90658000, 63.6700, 3.38),
    ('Eta Cep', 20.75483333, 61.8389, 3.43),
    ('Lambda Aql', 19.10414000, -4.8825, 3.44),
    ('Sheliak', 18.83466667, 33.3628, 3.45),
    ('Gamma Sge', 19.97928000, 19.4922, 3.47),
    ('Iota Cep', 22.82800000, 66.2006, 3.52),
    ('Tarf', 8.27525333, 9.1856, 3.52),
    ('Ain', 4.47694667, 19.1803, 3.53),
    ('Wasat', 7.33538667, 21.9822, 3.53),
    ('Meissa', 5.58564000, 9.9342, 3.54),
    ('Zeta Lep', 5.78258000, -14.8219, 3.55),
    ('Tau Ori', 5.29344667, -6.8444, 3.60),
    ('Atlas', 3.81936000, 24.0533, 3.63),
    ('Electra', 3.74792000, 24.1133, 3.70),
    ('Alshain', 19.92188667, 6.4067, 3.71),
    ('Delta Cep', 22.48619333, 58.4153, 3.75),
    ('Kappa Cyg', 19.28505333, 53.3686, 3.77),
    ('Iota2 Cyg', 19.49508000, 51.7297, 3.79),
    ('31 Cyg', 20.22719333, 46.7414, 3.79),
    ('Delta Sge', 19.78980667, 18.5342, 3.82),
    ('Epsilon Dra', 19.80288667, 70.2678, 3.83),
    ('109 Her', 18.39497333, 21.7697, 3.84),
    ('Alpha Sct', 18.58678000, -8.2442, 3.85),
    ('Maia', 3.76378000, 24.3678, 3.87),
    ('Eta Cyg', 19.93844667, 35.0833, 3.89),
    ('Rho1 Sgr', 19.36122000, -17.8472, 3.93),
    ('50 Cas', 2.05724667, 72.4214, 3.98),
    ('32 Cyg', 20.25786000, 47.7144, 3.98),
    ('Epsilon Aql', 18.99372000, 15.0683, 4.02),
    ('12 Aql', 19.02800000, -5.7389, 4.02),
    ('13 Lyr', 18.92224667, 43.9461, 4.04),
    ('Merope', 3.77211333, 23.9483, 4.18),
    ('Taygeta', 3.75347333, 24.4672, 4.30),
)


@dataclass(frozen=True)
class Moon:
    phase: float
    tilt: float
    pos: tuple[float, float]
    radius: float


def moon_for(args):
    w, h = args.size
    if args.location == 'everest':
        phase = 0.82
        tilt, pos = (28, (0.75, 0.21)) if w < h else (30, (0.21, 0.23))
    elif args.location == 'bierstadt':
        phase, tilt, pos = 0.74, 20, (0.23, 0.23)
    elif args.location == 'frozen-lake':
        phase, tilt, pos = 0.50, -16, (0.80, 0.22)
    elif args.mode == 'lockscreen':
        phase, tilt, pos = 0.66, -18, (0.80, 0.20)
    else:
        phase = 0.24
        tilt, pos = (-22, (0.27, 0.22)) if w < h else (-24, (0.77, 0.22))
    return Moon(phase if args.moon_phase is None else args.moon_phase,
                tilt if args.moon_tilt is None else args.moon_tilt,
                args.moon_pos or pos, 0.042 * min(w, h) * args.moon_scale)


def lock_zone(x, y, pad=0):
    return ((0.34 - pad <= x <= 0.66 + pad and 0.05 - pad <= y <= 0.34 + pad)
            or math.hypot(x - 0.5, y - 0.42) < 0.14 + pad)


def moon_plate(image, sc, p, moon, color):
    """Light a sphere on the terrain's Bayer lattice, with a screen-up positive Y."""
    cx, cy = (f * n for f, n in zip(moon.pos, image.size))
    r = moon.radius
    # This art director's phase dial is not a linear fraction of a synodic
    # month. Interpolate the Sun's orbital angle through the named keyframes.
    angle = math.radians(np.interp(moon.phase,
                         (0, 0.24, 0.50, 0.66, 0.70, 0.74, 0.78, 0.82, 1),
                         (0,   57,   90,  111,  180,  242,  270,  319, 360)))
    tilt = math.radians(moon.tilt)
    x0, y0 = math.floor(max(0, cx - r) / p), math.floor(max(0, cy - r) / p)
    x1 = math.ceil(min(image.width, cx + r) / p)
    y1 = math.ceil(min(image.height, cy + r) / p)
    i, j = np.ogrid[y0:y1, x0:x1]
    nx, ny = ((j + 0.5) * p - cx) / r, (cy - (i + 0.5) * p) / r
    z2 = 1 - nx * nx - ny * ny
    nz = np.sqrt(np.maximum(0, z2))
    mu = math.sin(angle) * (nx * math.cos(tilt) + ny * math.sin(tilt)) - math.cos(angle) * nz
    density = 0.88 * np.maximum(mu, 0) ** 0.38
    lit = (z2 >= 0) & (density > BAYER[i % 8, j % 8])
    # Occlude whole printed cells, not just their centres.
    lit &= (i + 1) * p - 1 < sc.silhouette[j] * p
    mask = Image.fromarray(lit).resize(((x1 - x0) * p, (y1 - y0) * p), Image.Resampling.NEAREST)
    image.paste(ImageColor.getrgb(color), (x0 * p, y0 * p, x1 * p, y1 * p), mask)
    return round(cx), round(cy)


def bearing(view, peak):
    """Initial great-circle bearing, clockwise from true north."""
    a, b = math.radians(view[0]), math.radians(peak[0])
    d = math.radians(peak[1] - view[1])
    return math.degrees(math.atan2(math.cos(b) * math.sin(d),
                        math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d))) % 360


def horizontal(lat, lst, ra, dec):
    """J2000 equatorial to local geometric altitude and azimuth, in radians."""
    phi, delta = math.radians(lat), math.radians(dec)
    hour = math.radians(15 * (lst - ra))
    meridian = math.cos(delta) * math.cos(hour)
    east = -math.cos(delta) * math.sin(hour)
    north = math.cos(phi) * math.sin(delta) - math.sin(phi) * meridian
    up = math.sin(phi) * math.sin(delta) + math.cos(phi) * meridian
    return math.atan2(up, math.hypot(east, north)), math.atan2(east, north) % math.tau


def view_azimuth(place, args):
    return (bearing(place.view, place.peak) + args.yaw) % 360


def star_field(place, args):
    """Off-axis rectilinear camera; a single focal length for both screen axes."""
    w, h = args.size
    # Independent sky pitch compensates for the vertically exaggerated DEM.
    # At Glacier Gorge the 3:2 field looks higher, towards Gemini, at the same LST.
    lst, pitch = {
        'lake-isabelle': (7.5, 37 if w < h else 32.5),
        'bierstadt': (18.5, 66),
        'frozen-lake': (7.7, 56 if w / h < 1.6 else 35),
        'everest': (2.6, 41),
    }.get(args.location, (7.5, 32.5))
    az0 = view_azimuth(place, args)
    fov = 48 if w < h else (115 if w > 3 * h else 75)
    # Solve atan(cx/f) + atan((w-cx)/f) = horizontal FOV for a shifted lens.
    cx = w * place.center
    cot = w / math.tan(math.radians(fov))
    focal = (cot + math.sqrt(cot * cot + 4 * cx * (w - cx))) / 2
    cx += w * args.pan_x / 3000
    beta = math.radians(pitch)
    stars = []
    for name, ra, dec, mag in STARS:
        alt, az = horizontal(place.peak[0], lst, ra, dec)
        if alt <= 0:
            continue
        delta = az - math.radians(az0)
        forward, east = math.cos(alt) * math.cos(delta), math.cos(alt) * math.sin(delta)
        depth = forward * math.cos(beta) + math.sin(alt) * math.sin(beta)
        if depth <= 0:
            continue
        up = math.sin(alt) * math.cos(beta) - forward * math.sin(beta)
        x, y = round(cx + focal * east / depth), round(h / 2 - focal * up / depth)
        if 1 <= x < w - 1 and 1 <= y < h - 1:
            stars.append((name, mag, x, y, math.degrees(alt)))
    return az0, lst, fov, stars


def star_plate(image, sc, place, args, colors):
    az0, lst, fov, candidates = star_field(place, args)
    w, h = image.size
    p = args.pixel_size
    draw = ImageDraw.Draw(image, 'RGBA')
    tint = ImageColor.getrgb(colors.line)
    if colors.is_dark:
        tint = tuple(round(0.65 * white + 0.35 * line)
                     for white, line in zip((238, 244, 250), tint))
    wide = w > 3 * h
    fine = args.scale_style == 'v3' and p == 2
    core_size = 3 if fine else max(2, p - 1)
    core = max(1, math.floor(core_size * args.star_scale + 0.5))
    dot = max(1, math.floor(2 * args.star_scale + 0.5))
    visible = []
    for name, mag, x, y, alt in candidates:
        # A sparkle is a square plus four disjoint arms. Keep the projected
        # center inside the core, even for an even-width pixel grid.
        size = core if mag <= (1.2 if fine else 2.3) else dot
        if fine and mag <= 1.2:
            alpha, arm_alpha, arm = 0.88, 0.42, dot
        elif fine:
            alpha, arm_alpha, arm = (0.72 if mag <= 2.3 else 0.45 if mag <= 3.3 else 0.26), 0, 0
        elif mag <= 1.2:
            alpha, arm_alpha, arm = (0.95, 0.55, core) if wide else (0.91, 0.48, core)
        elif mag <= 2.3:
            alpha, arm_alpha, arm = (0.80 if wide else 0.74), 0.22, int(mag < 1.8)
        else:
            # Keep the fainter Pleiads and field stars quieter than tier 3.
            alpha, arm_alpha, arm = (0.50 if mag <= 3.3 else 0.28), 0, 0
        lo, hi = (size - 1) // 2, size // 2
        x0, x1, y0, y1 = x - lo, x + hi, y - lo, y + hi
        extra = int(fine and arm and hi != lo)
        first, last = max(0, x0 - arm - extra) // p, min(w - 1, x1 + arm) // p
        horizon = min(sc.silhouette[first:last + 1]) * p
        if y1 + arm + 2 * p >= horizon:
            continue
        reach = math.sqrt(2) * (hi + arm)
        fade = smooth(alt / 6)
        if args.moon:
            mx, my = args.moon.pos
            distance = math.hypot(x - mx * w, y - my * h)
            if distance <= args.moon.radius + reach:
                continue
            fade *= smooth((distance - args.moon.radius - p) / (1.4 * args.moon.radius))
        if args.mode == 'lockscreen' and lock_zone(x / w, y / h, reach / min(w, h)):
            fade *= 0.26
        opacity = round(255 * alpha * fade)
        if not opacity:
            continue
        draw.rectangle((x0, y0, x1, y1), fill=(*tint, opacity))
        if arm:
            # The fine print uses 1px-wide rays instead of matching the core width.
            mid = 0 if fine else hi - lo
            glint = (*tint, round(255 * arm_alpha * fade))
            draw.rectangle((x, y0 - arm - extra, x + mid, y0 - 1), fill=glint)
            draw.rectangle((x, y1 + 1, x + mid, y1 + arm), fill=glint)
            draw.rectangle((x0 - arm - extra, y, x0 - 1, y + mid), fill=glint)
            draw.rectangle((x1 + 1, y, x1 + arm, y + mid), fill=glint)
        visible.append(name)
    return dict(az0=az0, lst_hours=lst, fov_deg=fov, star_count=len(visible),
                brightest_stars=visible[:6])


def halftone(xx, yy, tone, cell, angle=15.0):
    a = math.radians(angle)
    X = xx * math.cos(a) + yy * math.sin(a)
    Y = -xx * math.sin(a) + yy * math.cos(a)
    fx = np.mod(X, cell) - cell / 2.0
    fy = np.mod(Y, cell) - cell / 2.0
    return np.clip(cell * 0.62 * np.sqrt(np.clip(tone, 0.0, 1.0)) - np.hypot(fx, fy) + 0.5, 0.0, 1.0)


def riso_sun_radius(args):
    return max(2, round(sun_radius(args) * 2.10))


def riso_plate(image, sc, g, place, args, colors, peak):
    """Two-drum Risograph fluorescent-pink sun, diagonal halftone sky glow, and sunlit slope blush."""
    w, h = image.size
    p = args.pixel_size
    s = h / 1000.0
    base_r = sun_radius(args)
    r = riso_sun_radius(args)
    sky_line = sc.silhouette * p
    summit = peak[0] * p if peak is not None else w / 2
    target = 0.72 if summit <= w / 2 else 0.28
    reach = max(1, round(base_r / p))
    ridge = ndi.gaussian_filter1d(np.minimum(sky_line, h), max(1, reach / 6))
    cols = np.arange(reach, sc.W - reach)
    xs = cols * p + p // 2
    valid = (xs > 0.16 * w) & (xs < 0.84 * w) & (np.abs(xs - summit) > 2.1 * base_r)
    if args.mode == 'lockscreen':
        valid &= np.abs(xs - w / 2) > 0.14 * w + r
    elif args.split_dual or w > 3 * h:
        valid &= np.abs(xs - w / 2) > 1.15 * r
    valid &= (ridge[cols] < 0.88 * h) & (ridge[cols] > 1.25 * r)
    if not valid.any():
        return None
    cols_v, xs_v = cols[valid], xs[valid]
    valley = ridge[cols_v] - np.maximum(ridge[cols_v - reach], ridge[cols_v + reach])
    row = sc.Y.argmin(axis=0)
    edge = sc.edge_fade(sc.u_at(row, np.arange(sc.W)), sc.vs[row])
    support = ndi.minimum_filter1d(edge, 2 * reach + 1)
    score = valley / base_r - 0.78 * np.abs(xs_v / w - target) + support[cols_v]
    k = score.argmax()
    cx = int(xs_v[k])
    cy = max(round(float(ridge[cols_v[k]]) - 0.42 * r), r + round(0.06 * h))

    # Measure the summit callout box on an empty canvas so halftone dots naturally
    # shrink around the Baskerville type (no visible rectangular knockout).
    probe = Image.new('RGB', image.size, ImageColor.getrgb(colors.bg))
    callout = annotate(probe, sc, place, args, colors, peak, dict(celestial_pos=(cx, cy)))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky_col = np.repeat(sky_line, p)[:w]
    sky_mask = (yy < sky_col[None, :]).astype(np.float32)

    d = np.hypot(xx - cx, yy - cy)
    halo_tone = np.clip(1.0 - d / (1.55 * h), 0.0, 1.0) ** 1.75 * 0.80 * sky_mask
    if callout and 'box' in callout:
        bl, bt, br, bb = callout['box']
        bx, by = 0.5 * (bl + br), 0.5 * (bt + bb)
        rx = max(1.0, 0.5 * (br - bl) + 34.0 * s)
        ry = max(1.0, 0.5 * (bb - bt) + 26.0 * s)
        ed = np.hypot((xx - bx) / rx, (yy - by) / ry)
        relief = smooth(np.clip((ed - 0.58) / 0.82, 0.0, 1.0))
        halo_tone *= relief

    pink = halftone(xx, yy, halo_tone, cell=11.0 * s, angle=15.0) * sky_mask
    sun_disc = np.clip((r - d) / 1.5, 0.0, 1.0) * sky_mask * 0.92
    pink = np.maximum(pink, sun_disc)

    g_mask_hr = np.repeat(np.repeat(g['mask'].astype(np.float32), p, axis=0), p, axis=1)[:h, :w]
    g_shade_hr = np.repeat(np.repeat(g['shade'].astype(np.float32), p, axis=0), p, axis=1)[:h, :w]
    g_edge_hr = np.repeat(np.repeat(g['edge'].astype(np.float32), p, axis=0), p, axis=1)[:h, :w]
    g_h_hr = np.repeat(np.repeat(g['h'].astype(np.float32), p, axis=0), p, axis=1)[:h, :w]
    y_env = np.repeat(np.repeat(
        envelope(sc, *np.meshgrid(np.arange(sc.W), np.arange(sc.H))).astype(np.float32),
        p, axis=0), p, axis=1)[:h, :w]
    pres = np.clip((g_h_hr - 0.12) / 1.25, 0.0, 1.0) * y_env * g_edge_hr
    slope_tone = g_mask_hr * pres * (g_shade_hr ** 2) * 0.48
    pink = np.maximum(pink, halftone(xx, yy, slope_tone, cell=6.8 * s, angle=15.0))

    rng = np.random.default_rng(42)
    tex = np.clip(
        1.0 - 0.20 * np.abs(rng.standard_normal((h, w)).astype(np.float32))
        * ndi.gaussian_filter(rng.random((h, w)).astype(np.float32), 1.4),
        0.0, 1.0,
    )
    pink = ndi.shift(pink, (-2.2 * s, 3.2 * s), order=1) * tex

    base_rgb = np.asarray(image, dtype=np.float32) / 255.0
    pink_rgb = np.array(ImageColor.getrgb(args.riso_color), dtype=np.float32) / 255.0
    out_rgb = base_rgb * (1.0 - pink[..., None] * (1.0 - pink_rgb[None, None, :]))
    image.paste(Image.fromarray(np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)))
    return cx, cy


def sky_plate(image, sc, g, place, args, colors, peak):
    sky = dict(celestial_pos=None, star_count=0, brightest_stars=[])
    if args.stars == 'on' or (args.stars == 'auto' and colors.is_dark):
        sky.update(star_plate(image, sc, place, args, colors))
    if args.moon:
        moon = args.moon
        sky['celestial_pos'] = moon_plate(image, sc, args.pixel_size, moon, colors.celestial)
        sky['moon'] = dict(phase=moon.phase, tilt=moon.tilt, pos=moon.pos, radius=moon.radius)
    elif args.celestial == 'sun' and args.riso_glow and not colors.is_dark:
        sky['celestial_pos'] = riso_plate(image, sc, g, place, args, colors, peak)
        sky['riso_glow'] = args.riso_color
    elif args.celestial == 'sun':
        sky['celestial_pos'] = sun_plate(image, sc, args, colors, peak)
    return sky


def sun_radius(args):
    return max(2, round(min(args.size) * (0.077 if args.mode == 'lockscreen' else 0.092)))


def sun_plate(image, sc, args, colors, peak):
    """Score notches on the projected skyline, then print strictly on the sky side."""
    w, h = image.size
    p = args.pixel_size
    locked = args.mode == 'lockscreen'
    r = sun_radius(args)
    sky = sc.silhouette * p
    # Look on the opposite side from the summit, favoring hollows flanked by
    # higher crests. Lockscreens also exclude a central ring and the top 45%.
    summit = peak[0] * p if peak is not None else w / 2
    target = 0.72 if summit <= w / 2 else 0.28
    reach = max(1, round(r / p))
    ridge = ndi.gaussian_filter1d(np.minimum(sky, h), max(1, reach / 6))
    cols = np.arange(reach, sc.W - reach)
    xs = cols * p + p // 2
    valid = (xs > 0.15 * w) & (xs < 0.85 * w) & (np.abs(xs - summit) > 2.1 * r)
    if locked:
        valid &= np.abs(xs - w / 2) > 0.14 * w + r
    elif w > 3 * h:
        valid &= np.abs(xs - w / 2) > 1.5 * r
    valid &= (ridge[cols] < 0.88 * h) & (ridge[cols] > 1.4 * r)
    if not valid.any():
        return None
    cols, xs = cols[valid], xs[valid]
    valley = ridge[cols] - np.maximum(ridge[cols - reach], ridge[cols + reach])
    # A distant DEM boundary can be geometrically high but completely faded
    # on the print. Prefer a visible silhouette across the whole disc.
    row = sc.Y.argmin(axis=0)
    edge = sc.edge_fade(sc.u_at(row, np.arange(sc.W)), sc.vs[row])
    support = ndi.minimum_filter1d(edge, 2 * reach + 1)
    score = valley / r - 0.78 * abs(xs / w - target) + support[cols]
    k = score.argmax()
    cx = int(xs[k])
    cy = max(round(float(ridge[cols[k]]) - 0.36 * r), math.ceil(0.45 * h) + r if locked else r)
    x0, y0 = max(0, cx - r - p), max(0, cy - r - p)
    x1, y1 = min(w, cx + r + p), min(h, cy + r + p)
    y, x = np.ogrid[y0:y1, x0:x1]
    radius = np.hypot(x - cx, y - cy)
    hatch = np.where((y - cy) % 3 == 0, 0.68, 0.055)
    alpha = np.clip(r + 0.5 - radius, 0, 1) * hatch * (y < sky[x // p])
    mask = Image.fromarray(np.rint(255 * alpha).astype(np.uint8))
    image.paste(ImageColor.getrgb(colors.celestial), (x0, y0, x1, y1), mask)
    return cx, cy


def registration(draw, w, h, colors):
    inset = round(0.032 * min(w, h))
    hair = (*ImageColor.getrgb(colors.line), 46)
    draw.rectangle((inset, inset, w - inset - 1, h - inset - 1), outline=hair)
    for x in (inset, w - inset - 1):
        for y in (inset, h - inset - 1):
            draw.line((x - 5, y, x + 5, y), fill=hair)
            draw.line((x, y - 5, x, y + 5), fill=hair)
    # A carved two-part seal in the margin, not an invented written character.
    x, y = inset + 10, h - inset - 29
    stamp = (*ImageColor.getrgb(colors.accent), 195)
    draw.rectangle((x, y, x + 9, y + 17), outline=stamp)
    for offset in (2, 10):
        draw.line((x + 3, y + offset + 4, x + 3, y + offset, x + 6, y + offset,
                   x + 6, y + offset + 4), fill=stamp, width=2)


def degree_minutes(value, hemispheres):
    degrees, minutes = divmod(round(abs(value) * 60), 60)
    return f"{degrees}°{minutes:02}'{hemispheres[value < 0]}"


def type_mask(text, font, opacity):
    """Keep glyph coverage and ink opacity separate from the paper beneath."""
    left, top, right, bottom = font.getbbox(text, anchor='lb')
    mask = Image.new('L', (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, anchor='lb', fill=opacity)
    return mask


def clear_sky(image, sc, args, colors, sky, box):
    """Test the entire callout, including the elbow and datum, in output pixels."""
    w, h = image.size
    left, top, right, bottom = box
    pad = max(4, round(min(w, h) * 0.015))
    if min(left, top, w - right, h - bottom) < pad:
        return False
    if (args.split_dual or w > 3 * h) and left - pad <= w // 2 <= right + pad:
        return False
    if args.mode == 'lockscreen':
        nx = min(max(0.5, left / w), right / w)
        ny = min(max(0.42, top / h), bottom / h)
        if top <= 0.34 * h or lock_zone(nx, ny):
            return False
    p = args.pixel_size
    if bottom + p >= p * sc.silhouette[left // p:math.ceil(right / p)].min():
        return False
    # Reserve the whole disc, including a crescent's unlit side.
    if sky['celestial_pos'] is not None:
        cx, cy = sky['celestial_pos']
        if args.moon:
            radius = args.moon.radius
        elif args.riso_glow and not colors.is_dark:
            radius = riso_sun_radius(args)
        else:
            radius = sun_radius(args)
        if math.hypot(max(left - cx, cx - right, 0), max(top - cy, cy - bottom, 0)) <= radius + p:
            return False
    if args.riso_glow and not colors.is_dark:
        return True
    # Avoid printed stars and registration marks; allow the paper's grain.
    return all(lo >= bg - 4 and hi <= bg + 4 for (lo, hi), bg in
               zip(image.crop(box).getextrema(), ImageColor.getrgb(colors.bg)))


EDITORIAL_COLLECTIONS = (
    (Path('/System/Library/Fonts/Supplemental/Baskerville.ttc'), 2),
    (Path('/System/Library/Fonts/Palatino.ttc'), 1),
)


def editorial_fonts(size, small):
    """Select a matched family, including when a collection lacks its italic."""
    for path, italic_index in EDITORIAL_COLLECTIONS:
        if path.is_file():
            try:
                return (ImageFont.truetype(str(path), size, index=0),
                        ImageFont.truetype(str(path), small, index=italic_index))
            except OSError:
                continue
    fonts = Path(matplotlib.get_data_path()) / 'fonts/ttf'
    return (ImageFont.truetype(str(fonts / 'DejaVuSerif.ttf'), size),
            ImageFont.truetype(str(fonts / 'DejaVuSerif-Italic.ttf'), small))


def summit_title(image, sc, place, args, colors, sky, x, y, arm):
    w, h = image.size
    base = min(w, h) * (0.86 if w < h else 1.0)
    if colors.is_dark:
        size = max(12, round(base / 82))
        small = max(10, round(size * 0.74))
        main_alpha, sub_alpha, leader_alpha, stroke = 112, 80, 68, 0.75
    else:
        size = max(14, round(base / 64))
        small = max(11, round(size * 0.72))
        main_alpha, sub_alpha, leader_alpha, stroke = 176, 126, 105, 0.85
    regular, italic = editorial_fonts(size, small)
    coords = place.map_coords
    if coords is None:
        lat, lon = sc.t.summit
        coords = f"{degree_minutes(lat, 'NS')} {degree_minutes(lon, 'EW')}"
    detail = f'{place.elevation or round(sc.t.peak_m):,} m  ·  {coords}'
    title = type_mask(place.name, regular, main_alpha)
    elevation = type_mask(detail, italic, sub_alpha)
    width = max(title.width, elevation.width)
    # Prefer the left, except near a left edge or on the right-hand monitor.
    dual = args.split_dual or w > 3 * h
    preferred = 1 if x < 0.3 * w or (dual and x > w // 2) else -1
    mid = y - round(2.05 * size)
    gap = round(0.13 * size)
    top = mid - gap - title.height
    for side in (preferred, -preferred):
        bend = x + side * round(1.8 * size)
        end = bend + side * round(0.83 * size)
        edge = end + side * round(0.42 * size)
        left, right = (x - arm, edge + width) if side > 0 else (edge - width, x + arm + 1)
        box = left, top, right, y + arm + 1
        if not clear_sky(image, sc, args, colors, sky, box):
            continue

        # Rasterise only this small callout. Agg integrates fractional
        # coverage along the diagonal without filtering the native Bayer grid.
        canvas = RendererAgg(right - left, box[3] - top, 72)
        transform = Affine2D().scale(1, -1).translate(0.5 - left, box[3] - 0.5)
        line = [(end, mid), (bend, mid), (x + side * 6, y - 6)]
        LineCollection([line], colors=[(0, 0, 0, leader_alpha / 255)], linewidths=stroke,
                       capstyle='round', joinstyle='round', snap=False,
                       transform=transform, antialiaseds=True).draw(canvas)
        mask = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, 3])
        for row, y0 in ((title, top), (elevation, mid + gap)):
            x0 = edge if side > 0 else edge - row.width
            mask.paste(row, (x0 - left, y0 - top))
        image.paste(colors.line, box, mask)
        return dict(title=place.name, detail=detail, sizes=(size, small), box=box, datum=(x, y))


def annotate(image, sc, place, args, colors, peak, sky):
    w, h = image.size
    if args.scroll_frame and colors.paper_grain and args.mode == 'desktop':
        registration(ImageDraw.Draw(image, 'RGBA'), w, h, colors)
    if peak is None:
        return
    p = args.pixel_size
    x = round((peak[0] + 0.5) * p)
    col = min(round(peak[0]), sc.W - 1)
    y = round(sc.silhouette[col] * p - max(8, 0.012 * min(w, h)))
    arm = 3 if min(w, h) >= 1400 else 2
    mark = x - arm, y - arm, x + arm + 1, y + arm + 1
    if not clear_sky(image, sc, args, colors, sky, mark):
        return
    callout = None
    if args.label_style != 'none':
        callout = summit_title(image, sc, place, args, colors, sky, x, y, arm)
    if not args.no_summit_mark:
        # Paint once so the two strokes don't double the opacity at the center.
        mask = Image.new('L', (2 * arm + 1, 2 * arm + 1))
        draw = ImageDraw.Draw(mask)
        alpha = 145 if colors.is_dark else 255
        draw.line((0, arm, 2 * arm, arm), fill=alpha)
        draw.line((arm, 0, arm, 2 * arm), fill=alpha)
        image.paste(colors.accent, mark, mask)
    return callout


def render(args):
    colors = PALETTES[args.palette]
    place, path, t = terrain_for(args)
    sc = frame(t, place, args)
    image, g, hit = print_plate(sc, args, colors)
    peak = sc.peaks_screen([sc.t.summit])[0]
    sky = sky_plate(image, sc, g, place, args, colors, peak)
    survey_plate(image, sc, g, args, colors)
    # Audit terrain before the graphic annotations, which are deliberately outside the DEM.
    below = np.arange(sc.H)[:, None] > sc.Y[0] + 1
    under = np.count_nonzero(below & g['mask'])
    water = g.get('lake')
    visible = int(water.sum()) if water is not None else 0
    details = {}
    if args.scale_style == 'v3':
        if place.foreground_lake:
            primary = int(np.count_nonzero(water & (g['h'] > t.m_to_h((t.lake_m + t.foreground_m) / 2))))
            details.update(primary_lake_cells=primary, foreground_lake_cells=visible - primary)
        details.update(scale_style='v3', line_spacing=args.line_spacing, relief=args.relief or place.relief)
    terrain_cells = int(g['mask'].sum())
    callout = annotate(image, sc, place, args, colors, peak, sky)
    if callout:
        details['callout'] = callout
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    if args.split_dual:
        w, h = image.size
        for side, left, right in [('left', 0, w // 2), ('right', w // 2, w)]:
            image.crop((left, 0, right, h)).save(out.with_name(f'{out.stem}_{side}.png'))
    raw_colors = image.getcolors(maxcolors=65536) or []
    counts = {rgb: count for count, rgb in raw_colors}
    pct = lambda color: round(100 * counts.get(ImageColor.getrgb(color), 0) / math.prod(image.size), 3)
    ground = pct(colors.bg)
    if colors.paper_grain:
        bg = ImageColor.getrgb(colors.bg)
        ground = round(100 * sum(counts.get(tuple(c + d for c in bg), 0) for d in range(-4, 5))
                       / math.prod(image.size), 3)
    return dict(output=str(out), size=image.size, dem=str(path), kind=t.shape['kind'],
                summit=t.summit, found_m=round(t.peak_m), real_m=place.elevation,
                extent_km=t.extent_km, base_m=round(t.base_m, 1), water=t.water is not None,
                palette=args.palette, pixel_size=args.pixel_size, camh=sc.camh, view=place.view,
                visible_lake_cells=visible, lake_pct_of_terrain=round(100 * visible / max(1, terrain_cells), 3),
                **sky, **details, ground_pct=ground,
                zoom=round(sc.zoom, 3), skyline=round(float(sc.silhouette.min() / sc.H), 4),
                bg_pct=pct(colors.bg), primary_pct=pct(colors.dither_primary),
                secondary_pct=pct(colors.dither_secondary), terrain_pct=round(100 * g['mask'].mean(), 2),
                ink_on_terrain_pct=round(100 * hit.sum() / max(1, terrain_cells), 2),
                below_near_cells=int(under))


def coordinates(value):
    lat, lon = map(float, value.split(','))
    if not (-85 < lat < 85 and -180 <= lon <= 180):
        raise argparse.ArgumentTypeError('expected Web Mercator latitude,longitude')
    return lat, lon


def dimensions(value):
    w, h = map(int, value.lower().split('x'))
    if min(w, h) < 1:
        raise argparse.ArgumentTypeError('expected positive WIDTHxHEIGHT')
    return w, h


def positive(value):
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError('expected a positive number')
    return v


def fraction(value):
    v = float(value)
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError('expected a fraction from 0 to 1')
    return v


def moon_position(value):
    if value == 'auto':
        return None
    x, y = value.split(',')
    return fraction(x), fraction(y)



def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--location', choices=PLACES)
    ap.add_argument('--peak', type=coordinates, metavar='LAT,LON')
    ap.add_argument('--from', dest='view', type=coordinates, metavar='LAT,LON')
    ap.add_argument('--theme', choices=CLASSIC, default='day', help='classic print, without a disc')
    ap.add_argument('--palette', choices=PALETTES, help='named print palette; overrides --theme')
    ap.add_argument('--scale-style', choices=('v2', 'v3'), default='v2',
                    help='v2: original framing; v3: fine lithograph with wide alpine viewpoints')
    ap.add_argument('--celestial', choices=('auto', 'sun', 'moon', 'none'),
                    help='default: auto for named palettes, none for legacy --theme')
    ap.add_argument('--moon-phase', type=fraction, help='phase dial: .24 waxing crescent, .50 quarter, '
                    '.66 waxing gibbous, .70 full, .74 waning gibbous, .82 waning crescent')
    ap.add_argument('--moon-pos', type=moon_position, metavar='X,Y|auto', default='auto',
                    help='normalized disc center, measured from the upper left')
    ap.add_argument('--moon-tilt', type=float, help='lunar lighting rotation in degrees')
    ap.add_argument('--moon-scale', type=positive, default=1.0, help='disc radius multiplier')
    ap.add_argument('--stars', choices=('auto', 'on', 'off'), default='auto', help='auto: dark palettes only')
    ap.add_argument('--star-scale', type=positive, default=1.0, help='native pixel star size multiplier')
    ap.add_argument('--scroll-frame', action='store_true', help='registration border and seal on paper desktops')
    ap.add_argument('--riso-glow', action='store_true',
                    help='two-drum Risograph pink sun, diagonal halftone sky glow, and sunlit slope blush on light plates')
    ap.add_argument('--riso-color', default='#FF4785', help='Risograph spot ink hex color for --riso-glow')
    ap.add_argument('--collar', choices=('off',), default='off', help='bottom margins are always clear')
    ap.add_argument('--label-style', choices=('auto', 'editorial', 'none'), default='auto',
                    help='stacked summit callout on both desktops and lockscreens, or no text')
    ap.add_argument('--mode', choices=('desktop', 'lockscreen'), default='desktop')
    ap.add_argument('--size', type=dimensions, default=(1280, 720), metavar='WxH')
    ap.add_argument('--split-dual', action='store_true', help='also save seamless _left and _right crops')
    ap.add_argument('--no-summit-mark', action='store_true')
    ap.add_argument('--pixel-size', type=int, help='square Bayer pitch (v2: automatic, v3: 2)')
    ap.add_argument('--dither-levels', type=int, choices=(1, 2), default=2)
    ap.add_argument('--line-spacing', type=positive, help='survey spacing (v2: 0.62, v3: 0.54)')
    ap.add_argument('--zoom', type=positive, help='zoom multiplier for the selected lens')
    ap.add_argument('--relief', type=positive, help='override the scene vertical exaggeration')
    ap.add_argument('--extent', type=positive, help='terrain half-width in km')
    ap.add_argument('--yaw', type=float, default=0, help='orbit angle in degrees')
    ap.add_argument('--pan-x', type=float, default=0, help='rightward offset in 3000-wide reference pixels')
    ap.add_argument('--pan-y', type=float, default=0, help='downward offset from fitted skyline, reference pixels')
    ap.add_argument('--camh', type=float, help='camera height in normalized terrain units (location default)')
    ap.add_argument('--out', type=Path, required=True, help='output PNG inside work/')
    args = ap.parse_args(argv)
    if args.celestial is None:
        args.celestial = 'auto' if args.palette else 'none'
    args.palette = args.palette or args.theme
    if args.line_spacing is None:
        args.line_spacing = 0.54 if args.scale_style == 'v3' else 0.62
    if args.pixel_size is None:
        native = args.scale_style == 'v2' and min(args.size) >= 1400 and args.palette not in CLASSIC
        args.pixel_size = (4 if args.size[0] >= 2560 else 3) if native else 2
    if args.location is None and (args.peak is None or args.view is None):
        ap.error('choose --location or supply both --peak and --from')
    if not 1 <= args.pixel_size < min(args.size):
        ap.error('--pixel-size must be positive and smaller than both dimensions')
    if args.celestial == 'auto':
        args.celestial = 'moon' if PALETTES[args.palette].is_dark else 'sun'
    if args.moon_tilt is not None and not math.isfinite(args.moon_tilt):
        ap.error('--moon-tilt must be finite')
    args.moon = moon_for(args) if args.celestial == 'moon' else None
    if args.moon:
        # Reject collisions instead of moving or carving up the requested Moon.
        x, y = args.moon.pos
        guard = args.moon.radius + args.pixel_size
        if args.mode == 'lockscreen' and lock_zone(x, y, guard / min(args.size)):
            ap.error('Moon overlaps the clock or unlock ring; change --moon-pos or --moon-scale')
        if args.split_dual and abs(x - 0.5) * args.size[0] <= guard:
            ap.error('Moon crosses the monitor seam; change --moon-pos or --moon-scale')
    args.out = args.out.resolve()
    if args.out.suffix.lower() != '.png' or not args.out.is_relative_to(WORK):
        ap.error('--out must be a PNG inside work/')
    return args


if __name__ == '__main__':
    print(json.dumps(render(parse_args())))
