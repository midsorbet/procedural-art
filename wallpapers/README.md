# Alpine Terrain Wallpapers (Fork Addition)

Real-DEM procedural dithered alpine terrain wallpapers and lockscreens across
standard desktop, portrait, dual-monitor, and 3:2 laptop aspect ratios — built
on top of [`dogum/procedural-art`](https://github.com/dogum/procedural-art)'s
terrain engine.

[Download latest wallpaper release](https://github.com/midsorbet/procedural-art/releases/latest) ·
[Plates](#plates) · [How they are made](#how-they-are-made) · [Usage](#usage) · [License & attribution](#license)

> [!WARNING]
> **Everything in `wallpapers/` is entirely vibecoded.**
>
> LLMs (Google Gemini 4 Neon via Antigravity CLI, and OpenAI Codex
> `gpt-6.3-astra` via the OMP coding agent) wrote the renderer, dynamic HEIC
> bundling step, and documentation in this directory. The fork owner steered
> the aesthetics, locations, and lighting constraints and inspected the
> rendered images. Nobody has reviewed the code line by line. Use it at your
> own risk; see [wallpapers/LICENSE](LICENSE) for the provenance record and LLM
> disclaimer.

## Plates

[![16-plate contact sheet](contact_sheet.png)](contact_sheet.png)

| Layout | Directory | Subject | Day edition | Night edition | Resolution(s) |
|---|---|---|---|---|---|
| 16:9 desktop | `landscape-16x9/` | Lake Isabelle (Indian Peaks, CO) | `scroll-jade` (xuan-paper scroll + visible lake) | `cyber-cobalt` (waxing crescent + Orion/Taurus) | `2560×1440` + dynamic `.heic` |
| 9:16 portrait | `portrait-9x16/` | Lake Isabelle (Indian Peaks, CO) | `scroll-jade` | `cyber-cobalt` | `1440×2560` + dynamic `.heic` |
| 16:9 / 9:16 lockscreen | `landscape-16x9/`, `portrait-9x16/` | Mount Everest (Khumbu, Nepal/China) | `scroll-indigo` (archival indigo + vermilion sun) | `solar-amber` (waning crescent + East Khumbu stars) | `2560×1440` (+ dynamic `.heic`), `1440×2560` |
| 32:9 dual desktop | `dual-32x9/` | Mount Bierstadt & Sawtooth Ridge (CO) | `paper-map` (daylight vellum + dramatic Risograph pink sun & halftone glow) | `phosphor-jade` (waning gibbous + Summer Triangle) | `5120×1440` + exact `2560×1440` L/R splits |
| 16:9 lockscreen | `landscape-16x9/` | Frozen Lake / Glacier Gorge (RMNP, CO) | `scroll-jade` (visible Frozen Lake) | `retro-magenta` (first-quarter moon + Sirius/Orion) | `2560×1440` |
| 3:2 lockscreen | `laptop-3x2/` | Frozen Lake, Lake Isabelle, Mount Everest | `scroll-jade` | `retro-magenta`, `cyber-cobalt`, `solar-amber` | `2256×1504` |

## How they are made

- **Terrain & lakes (`wallpapers/render_wallpapers.py`)**: imports real
  elevation loading, landform analysis, perspective projection,
  floating-horizon hidden-surface removal, and engraved ridgeline primitives
  from `skills/procedural-terrain-art/scripts/` in this repository. Lake
  Isabelle (`3,314 m`) and Frozen Lake (`3,532 m`) are extracted directly from
  flat alpine lake basins inside the cached 30 m DEMs and projected in true 3D
  perspective.
- **Ordered Bayer dither + survey plate**: terrain shading is quantized onto a
  native 8×8 Bayer pixel grid (`2 px` fine lithographic Bayer grid across all
  resolutions, grand expansive sky framing, and a single delicate stacked
  Baskerville summit callout dynamically sized per plate and softened on Night
  editions) that never passes through anti-aliasing, then composited with a
  crisp Agg hairline survey ridgeline plate and subtle xuan-paper fiber texture
  on Day editions. Passing `--riso-glow` adds a two-drum Risograph fluorescent
  pink sun disc, 15° halftone sky bloom (with organic elliptical dot relief
  around the Baskerville callout), and sunlit slope overprint blush.
- **Real night skies**: 130 J2000 bright stars from the
  [Yale Bright Star Catalogue (BSC5P, via NASA HEASARC)](https://heasarc.gsfc.nasa.gov/W3Browse/star-catalog/bsc5p.html)
  are transformed via `(RA, Dec) → (Alt, Az)` from each location's real
  latitude, longitude, and camera compass bearing, occulted behind the real
  mountain silhouettes, scaled per native wallpaper pixel grid, and paired with
  3D-lit Bayer-dithered lunar phases.
- **Dynamic `.heic` bundles**: pairs Day and Night plates into a native 2-frame
  HEIC container with Apple `apple_desktop:apr` (`{"l": 0, "d": 1}`) Light/Dark
  Appearance XMP metadata via Apple `ImageIO`.

## Usage

From the repository root (with `requirements.txt` installed):

```bash
python wallpapers/render_wallpapers.py \
  --location lake-isabelle --scale-style v3 \
  --palette scroll-jade --scroll-frame \
  --size 2560x1440 \
  --out work/lake_isabelle_2560x1440_scroll_jade.png
```

Run `python wallpapers/render_wallpapers.py --help` to inspect all locations,
palettes, star-field, lunar-phase, and dual-split options. Generated outputs
and cached DEMs stay inside gitignored `work/`.

## License

Upstream `dogum/procedural-art` code remains licensed under
[Apache License 2.0](../LICENSE).

Original material in `wallpapers/` is dual-licensed under
**`MIT OR LicenseRef-VIBE-1.0`**, at your choice. See
[wallpapers/LICENSE](LICENSE) and the full license texts in
[wallpapers/LICENSES](LICENSES).

### Upstream & data attributions

- **[`dogum/procedural-art`](https://github.com/dogum/procedural-art)** — Apache
  License 2.0 ([../LICENSE](../LICENSE)).
- **AWS Terrain Tiles / Mapzen Joerd** — USGS 3DEP, SRTM, GMTED, and ETOPO1
  elevation data ([Joerd attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)).
- **OpenStreetMap contributors** — summit/viewpoint reference coordinates (ODbL).
- **Yale Bright Star Catalogue (BSC5P, via NASA HEASARC)** — J2000 star catalog.
- **Visual inspiration** — [Raycast `ray-so` PR #488](https://github.com/raycast/ray-so/pull/488)
  (E2B theme ordered-dither rock aesthetic) and `dogum/procedural-art`'s
  `survey` style.
