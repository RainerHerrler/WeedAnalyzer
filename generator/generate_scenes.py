#!/usr/bin/env python3
"""Synthetische Baumstreifen-Bilder mit Pixel-Labels (Helios / PyHelios).

Pro Szene entstehen ein RGB-Bild und eine Labelkarte mit den Klassen

    0 Hintergrund/Himmel, 1 Boden, 2 Gras, 3 Ackerwinde, 4 Baum (Stamm, Blaetter, Fruechte)

Die Szene ist ein Baumstreifen: eine Reihe Apfelbaeume, links und rechts davon
Grasnarbe (Fahrgasse), im Streifen offener Boden mit Beikraut. Als Beikraeuter
dienen die Ackerwinde (Helios-Pflanzenmodell "bindweed") und einzelne
Grasbueschel im Streifen. Das Gras der Narbe wird prozedural aus Halmen gebaut,
weil Helios keine Rasenpflanze mitbringt.

Aufruf (auf einem Rechner mit GPU und installiertem pyhelios3d):
    python generate_scenes.py --out ../generated --count 10 --seed 1

Grenzen: Boden ohne Textur, Gras aus einfachen Streifen, Pflanzenwuchs der
Winde ungeprueft gegen echte Pflanzen. Die Bilder zeigen, ob die Pipeline
funktioniert, ersetzen aber keine Felddaten.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pyhelios import Context, PlantArchitecture, RadiationModel, SolarPosition
from pyhelios.assets import get_asset_manager
from pyhelios.types import RGBcolor, int2, vec2, vec3

BANDS = ["red", "green", "blue"]
CLASSES = {0: "hintergrund", 1: "boden", 2: "gras", 3: "ackerwinde", 4: "baum"}
SOILS = ["soil_reflectivity_0002", "soil_reflectivity_0002", "soil_reflectivity_0002", "soil_reflectivity_0000", "soil_reflectivity_0003"]
LIBS = ["leaf_surface_spectral_library.xml", "bark_surface_spectral_library.xml",
        "fruit_surface_spectral_library.xml", "soil_surface_spectral_library.xml",
        "solar_spectrum_ASTMG173.xml"]
SUN = "solar_spectrum_direct_ASTMG173"


def sun_dir(zen, azi):
    z, a = math.radians(zen), math.radians(azi)
    return vec3(math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z))


def load_spectra(ctx):
    base = Path(get_asset_manager()._get_helios_build_path()) / "plugins/radiation/spectral_data"
    for f in LIBS:
        ctx.loadXML(str(base / f), quiet=True)


def set_leaf(ctx, uuids, name):
    if uuids:
        ctx.setPrimitiveDataString(uuids, "reflectivity_spectrum", f"{name}_leaf_reflectivity_0000")
        ctx.setPrimitiveDataString(uuids, "transmissivity_spectrum", f"{name}_leaf_transmissivity_0000")


def add_blade(ctx, rng, x, y, h, width, lean, colour, uuids):
    """Ein Grashalm aus 3 gekruemmten Segmenten (je 2 Dreiecke)."""
    segs = 3
    ang = rng.uniform(0, 2 * math.pi)
    dx, dy = math.cos(ang), math.sin(ang)
    prev_l = prev_r = None
    for i in range(segs + 1):
        t = i / segs
        off = lean * h * t * t
        cx, cy, cz = x + dx * off, y + dy * off, h * t
        w = width * (1.0 - 0.85 * t)
        px, py = -dy * w / 2, dx * w / 2
        left, right = vec3(cx - px, cy - py, cz), vec3(cx + px, cy + py, cz)
        if prev_l is not None:
            uuids.append(ctx.addTriangle(prev_l, prev_r, left, colour))
            uuids.append(ctx.addTriangle(prev_r, right, left, colour))
        prev_l, prev_r = left, right


def add_sward(ctx, rng, x0, x1, y0, y1, density, uuids, hmin=0.07, hmax=0.20, wmin=0.003, wmax=0.006):
    n = int((x1 - x0) * (y1 - y0) * density)
    for _ in range(n):
        g = rng.uniform(0.35, 0.6)
        add_blade(ctx, rng, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(hmin, hmax),
                  rng.uniform(wmin, wmax), rng.uniform(0.2, 0.9), RGBcolor(0.15, g, 0.08), uuids)


def add_tuft(ctx, rng, cx, cy, radius, blades, uuids):
    for _ in range(blades):
        r = radius * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        add_blade(ctx, rng, cx + r * math.cos(a), cy + r * math.sin(a), rng.uniform(0.08, 0.2),
                  rng.uniform(0.003, 0.006), rng.uniform(0.2, 0.9),
                  RGBcolor(0.18, rng.uniform(0.4, 0.62), 0.09), uuids)


def build_scene(ctx, rng, cfg):
    """Baut die Szene und liefert die Zahl der Winden und Grasbueschel."""
    load_spectra(ctx)
    plant = PlantArchitecture(ctx)
    plant.disableMessages()

    # Boden: Streifen und Fahrgasse als eine Flaeche; Gras liegt darauf.
    ground = ctx.addPatch(center=vec3(0, 3, 0), size=vec2(14, 14), color=RGBcolor(0.30, 0.22, 0.16))
    ctx.setPrimitiveDataString(ground, "reflectivity_spectrum", "soil_reflectivity_0002")
    ctx.setPrimitiveDataInt(ground, "label", 1)
    # Streifen: feine Kacheln mit zufaelligen Bodenspektren (Kruemelung/Helligkeit)
    sw = cfg["strip_halfwidth"]
    y_lo, y_hi, step = cfg["y_lo"], cfg["y_hi"], cfg["tile_step"]
    tiles = ctx.addTile(center=vec3(0, (y_lo + y_hi) / 2, 0.002), size=vec2(2 * sw + 0.3, y_hi - y_lo),
                        subdiv=int2(int((2 * sw + 0.3) / step), int((y_hi - y_lo) / step)),
                        color=RGBcolor(0.3, 0.22, 0.16))
    groups = {}
    for u in tiles:
        groups.setdefault(rng.choice(SOILS), []).append(u)
    for spec, uu in groups.items():
        ctx.setPrimitiveDataString(uu, "reflectivity_spectrum", spec)
    ctx.setPrimitiveDataInt(tiles, "label", 1)

    # Bauminnenreihe entlang y bei x = 0
    tree_uuids = []
    for ty in cfg["tree_y"]:
        plant.loadPlantModelFromLibrary("apple")  # baut immer das zuletzt geladene Modell
        pid = plant.buildPlantInstanceFromLibrary(vec3(0, ty, 0), cfg["tree_age"])
        leaf_ids = plant.getPlantLeafObjectIDs(pid)
        leaf_uu = ctx.getObjectPrimitiveUUIDs(leaf_ids) if leaf_ids else []
        fruit_ids = plant.getPlantFruitObjectIDs(pid)
        fruit_uu = ctx.getObjectPrimitiveUUIDs(fruit_ids) if fruit_ids else []
        all_uu = list(plant.getAllPlantUUIDs(pid))
        wood = list(set(all_uu) - set(leaf_uu) - set(fruit_uu))
        set_leaf(ctx, leaf_uu, "big_leaf_maple")
        if fruit_uu:
            ctx.setPrimitiveDataString(fruit_uu, "reflectivity_spectrum", "strawberry_reflectivity_0000")
        if wood:
            ctx.setPrimitiveDataString(wood, "reflectivity_spectrum", "bark_reflectivity_0000")
        tree_uuids += all_uu
    if tree_uuids:
        ctx.setPrimitiveDataInt(tree_uuids, "label", 4)

    # Grasnarbe in der Fahrgasse links und rechts
    sward = []
    for sign in (-1, 1):
        x0, x1 = (sw, sw + 3.0) if sign > 0 else (-sw - 3.0, -sw)
        add_sward(ctx, rng, x0, x1, y_lo, y_hi, cfg["sward_density"], sward)
    # Streifenrand: einzelne Halme ragen in den Streifen
    for sign in (-1, 1):
        edge0 = sw - 0.12 if sign > 0 else -sw
        add_sward(ctx, rng, edge0, edge0 + 0.12, y_lo, y_hi, cfg["sward_density"] * 0.7, sward)
    if cfg.get("central_sward"):
        # dichter, niedriger Rasen ueber die ganze Breite (auch im Streifen)
        add_sward(ctx, rng, -sw, sw, y_lo, y_hi, cfg["central_sward"], sward, hmin=0.04, hmax=0.10,
                  wmin=0.006, wmax=0.011)
    grass = list(sward)
    n_tuft = cfg["n_tufts"]
    for _ in range(n_tuft):
        add_tuft(ctx, rng, rng.uniform(-sw + 0.05, sw - 0.05), rng.uniform(y_lo + 0.1, y_hi - 0.1),
                 rng.uniform(0.03, 0.07), rng.randint(15, 40), grass)

    # Ackerwinde: junge Pflanzen im Streifen
    bind = []
    n_plants = 0
    for _ in range(cfg["n_bindweed"]):
        px, (py0, py1) = cfg["plant_x"], cfg["plant_y"]
        x = rng.uniform(-px, px)
        y = rng.uniform(py0, py1)
        age = rng.uniform(*cfg["bindweed_age"])
        plant.loadPlantModelFromLibrary("bindweed")
        pid = plant.buildPlantInstanceFromLibrary(vec3(x, y, 0), age)
        bind += list(plant.getAllPlantUUIDs(pid))
        n_plants += 1
    set_leaf(ctx, grass, "rice")
    if bind:
        set_leaf(ctx, bind, "soybean")
    ctx.setPrimitiveDataInt(grass, "label", 2)
    if bind:
        ctx.setPrimitiveDataInt(bind, "label", 3)
    return n_plants, n_tuft


def _expose(path, gain):
    """Belichtung im linearen Licht nachtraeglich einstellen (dunklerer, brauner Boden)."""
    if abs(gain - 1.0) < 1e-6:
        return
    a = (np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0) ** 2.2 * gain
    Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(path, quality=95)


def _rename(src, dst):
    Path(src).replace(dst)
    return str(dst)


def render(cfg, out_dir, name, seed):
    rng = random.Random(seed)
    ctx = Context()
    n_bind, n_tuft = build_scene(ctx, rng, cfg)
    with SolarPosition(ctx) as solar:
        solar.setAtmosphericConditions(pressure_Pa=101325.0, temperature_K=293.15, humidity_rel=0.5, turbidity=0.05)
        solar.enablePragueSkyModel()
        solar.updatePragueSkyModel(ground_albedo=0.25)
    with RadiationModel(ctx) as rad:
        for b in BANDS:
            rad.addRadiationBand(b)
            rad.setDirectRayCount(b, 200)
            rad.setDiffuseRayCount(b, 300)
            rad.setScatteringDepth(b, 3)
            rad.disableEmission(b)
        sid = rad.addCollimatedRadiationSource(sun_dir(cfg["sun_zenith"], cfg["sun_azimuth"]))
        rad.setSourceSpectrum(sid, SUN)
        rad.setSourceSpectrumIntegral(sid, 450.0 * cfg["sun_scale"], 400.0, 700.0)
        for b in BANDS:
            rad.setDiffuseSpectrum(b, SUN)
        rad.setDiffuseSpectrumIntegral(70.0 * cfg["sun_scale"], 400.0, 700.0)
        rad.addRadiationCameraFromLibrary(
            camera_label="cam", library_camera_label=cfg.get("camera", "Nikon_D700"),
            position=vec3(*cfg["cam_pos"]), lookat=vec3(*cfg["cam_look"]),
            antialiasing_samples=8, band_labels=BANDS)
        rad.updateGeometry()
        rad.runBand(BANDS)
        out_dir.mkdir(parents=True, exist_ok=True)
        rgb = rad.writeCameraImage(camera="cam", bands=BANDS, imagefile_base=name, image_path=str(out_dir))
        rgb = _rename(rgb, out_dir / f"{name}.jpg")
        _expose(rgb, cfg.get("exposure", 1.0))
        lab = rad.getPrimitiveDataLabelMap("cam", "label", padvalue=0.0)
    lab = np.nan_to_num(np.asarray(lab), nan=0.0).astype(np.uint8)
    # Helios schreibt die Zeilen von oben nach unten oder umgekehrt; gegen das RGB-Bild pruefen
    rgb_img = Image.open(rgb)
    if lab.shape != (rgb_img.height, rgb_img.width):
        lab = np.array(Image.fromarray(lab).resize(rgb_img.size, Image.NEAREST))
    Image.fromarray(lab).save(out_dir / f"{name}_label.png")
    shares = {CLASSES[c]: float((lab == c).mean() * 100) for c in CLASSES}
    meta = dict(name=name, seed=seed, n_bindweed=n_bind, n_tufts=n_tuft, cfg=cfg, label_share_percent=shares,
                note="Label 0 = Hintergrund; Anteil bezieht sich auf das ganze Bild")
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


# Profile fuer die Draufsicht. winde = Zielbereich der Windendeckung in %, per_plant = grobe
# Deckung je Pflanze im Bild (empirisch), edge/central = Halmdichte je m2, tufts = Grasbueschel.
PROFILES = {
    "A": dict(winde=(6.0, 8.0), per_plant=1.0, edge=500, central=0, tufts=(0, 2)),
    "B": dict(winde=(4.0, 6.0), per_plant=0.85, edge=2500, central=9000, tufts=(0, 2)),
    "C": dict(winde=(50.0, 65.0), per_plant=0.7, edge=3000, central=0, tufts=(3, 8)),
}


def make_cfg(rng, i, count, view="oblique", profile="A"):
    t = i / max(count - 1, 1)
    if view == "top":
        # Kamera senkrecht von oben, ca. 1 m hoch, zwischen zwei Baeumen (y = 1 und 4)
        y0 = rng.uniform(1.6, 2.6)
        prof = PROFILES[profile]
        winde = rng.uniform(*prof["winde"])
        view_cfg = dict(y_lo=y0 - 1.3, y_hi=y0 + 1.3, tile_step=0.006,
                        n_bindweed=max(0, int(round(winde / prof["per_plant"] + rng.uniform(-0.5, 0.5)))),
                        plant_x=0.42, plant_y=(y0 - 0.55, y0 + 0.55),
                        central_sward=prof["central"] * rng.uniform(0.7, 1.0), target_winde=winde,
                        cam_pos=(rng.uniform(-0.05, 0.05), y0 - 0.02, rng.uniform(0.95, 1.1)),
                        cam_look=(0.0, y0, 0.0))
    else:
        view_cfg = dict(y_lo=-1.0, y_hi=8.0, tile_step=0.015, n_bindweed=int(round(t * 60)),
                        plant_x=0.45, plant_y=(0.0, 7.0),
                        cam_pos=(rng.uniform(-0.15, 0.15), -2.3, rng.uniform(1.2, 1.6)),
                        cam_look=(0.0, 1.5, 0.0))
    return dict(
        view=view, exposure=(0.6 if view == "top" else 1.0), **view_cfg,
        strip_halfwidth=0.5, tree_y=([1.0, 4.0] if view != "top" else []), tree_age=rng.uniform(230, 300),
        sward_density=(rng.choice([900, 1300, 1800]) if view != "top" else PROFILES[profile]["edge"] * rng.uniform(0.6, 1.4)),
        n_tufts=(rng.randint(0, 6) if view != "top" else rng.randint(*PROFILES[profile]["tufts"])),
        bindweed_age=((6.0, rng.choice([12.0, 16.0])) if view != "top" or profile != "C" else (8.0, 16.0)),
        sun_zenith=rng.uniform(25, 55), sun_azimuth=rng.uniform(0, 360), sun_scale=rng.uniform(1.3, 1.9),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../generated")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--camera", default=None, help="Standard: Nikon_D700 (schraeg), iPhone12ProMAX (Draufsicht)")
    ap.add_argument("--view", choices=["oblique", "top"], default="oblique")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="A", help="Profil fuer --view top")
    a = ap.parse_args()
    out = Path(a.out)
    for i in range(a.count):
        seed = a.seed * 1000 + i
        cfg = make_cfg(random.Random(seed), i, a.count, a.view, a.profile)
        cfg["camera"] = a.camera or ("iPhone12ProMAX" if a.view == "top" else "Nikon_D700")
        meta = render(cfg, out, f"szene_{i:02d}", seed)
        print(meta["name"], "Winden:", meta["n_bindweed"], meta["label_share_percent"], flush=True)


if __name__ == "__main__":
    main()
