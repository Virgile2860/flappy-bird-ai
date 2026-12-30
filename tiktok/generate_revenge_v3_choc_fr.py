#!/usr/bin/env python3
"""
Generate TikTok / Shorts V3 CHOC (FR, >60s, ~62s, 1080x1920, 30 FPS):
  "15 000 parties pour humilier Claude... mon propre jeu a triché !"
Anti-0:01-swipe upgrades:
  - Provocative, lively fr-CA-AntoineNeural voiceover (+18% rate, +3Hz pitch)
  - Explosion + screen shake + Real SFX impact within the first 0.5 seconds!
  - CapCut-style word-by-word animated subtitles (millisecond-synced from WordBoundary)
    with power words highlighted in SHOCK RED / ELECTRIC YELLOW
  - Real Openverse CC0 SFX (whoosh, pop, impact, coin, fail, jump) + -14 LUFS mastering
  - Auto-generates 9:16 high-CTR cover image (cover_revanche_15k.png)
"""

import json
import math
import os
import random
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path("/Users/virgile/Desktop/Autres/Projet_IA_Flappy_Bird")
EXPORTS = BASE_DIR / "exports"
OUT_DIR = BASE_DIR / "tiktok"
VO_DIR = Path("/Users/virgile/.gemini/antigravity/brain/a56ce1a1-bd59-415a-a65d-d205b5870762/scratch/revenge_v3_choc_vo")
SFX_DIR = Path("/Users/virgile/.gemini/config/skills/virgile-lab-shorts/sfx_cache")
OUT_MP4 = OUT_DIR / "tiktok_revanche_15k_v3_choc_fr.mp4"
OUT_COVER = OUT_DIR / "cover_revanche_15k.png"
OUT_WAV = OUT_DIR / "_revenge_v3_audio.wav"

VW, VH = 1080, 1920
FPS = 30
SR = 44100

WIDTH, HEIGHT, GROUND_Y = 400, 600, 550
BIRD_X, BIRD_RADIUS = 90.0, 14.0
GRAVITY, JUMP_VELOCITY, MAX_VELOCITY = 0.5, -8.5, 12.0
PIPE_WIDTH = 60.0
BASE_PIPE_GAP, MIN_PIPE_GAP = 145.0, 96.0
BASE_PIPE_SPEED, MAX_PIPE_SPEED = 3.2, 6.2
BASE_PIPE_SPACING, MIN_PIPE_SPACING = 220.0, 160.0
GAP_MIN_Y, GAP_MAX_Y = 140.0, 410.0

C_BG = (13, 17, 23)
C_PANEL = (22, 27, 34)
C_BORDER = (48, 54, 61)
C_WHITE = (245, 247, 250)
C_MUTED = (148, 163, 184)
C_YELLOW = (250, 204, 21)
C_RED = (239, 68, 68)
C_GREEN = (34, 197, 94)

POWER_WORDS = {
    "éclatée", "humilier", "triché", "scandale", "exploser", "fini",
    "honte", "débile", "crasher", "meurent", "impossibles", "couronne", "chance", "génie",
}

COMPETITORS = {
    "claude":  {"name": "Claude",    "color": (217, 119, 87), "visor": (255, 230, 190), "path": EXPORTS / "llm_challenge/claude_brain.json"},
    "dqn15k":  {"name": "DQN 15k",   "color": (236, 72, 153), "visor": (252, 231, 243), "path": EXPORTS / "dqn_15k_best_brain.json"},
    "dqn":     {"name": "DQN 1.75k", "color": (139, 92, 246), "visor": (221, 214, 254), "path": EXPORTS / "dqn_best_brain.json"},
    "ga":      {"name": "GA 35g",    "color": (6, 182, 212),  "visor": (207, 250, 254), "path": EXPORTS / "ga_best_brain.json"},
}


def load_font(size, bold=True):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Black.ttf" if bold and size >= 46 else "",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_COVER_BIG = load_font(84, True)
FONT_COVER_MED = load_font(54, True)
FONT_SUB = load_font(52, True)
FONT_H1 = load_font(50, True)
FONT_H2 = load_font(40, True)
FONT_H3 = load_font(31, True)
FONT_BOLD = load_font(27, True)
FONT_SMALL = load_font(22, True)
FONT_TINY = load_font(18, True)
FONT_TAG = load_font(19, True)


def difficulty_params(score):
    return (
        min(MAX_PIPE_SPEED, BASE_PIPE_SPEED + score * 0.055),
        max(MIN_PIPE_GAP, BASE_PIPE_GAP - score * 0.9),
        max(MIN_PIPE_SPACING, BASE_PIPE_SPACING - score * 1.0),
    )


def forward(brain, obs):
    x = np.asarray(obs, dtype=np.float64)
    for layer in brain["layers"]:
        x = x @ np.asarray(layer["W"], dtype=np.float64) + np.asarray(layer["b"], dtype=np.float64)
        act = layer.get("activation", "linear")
        if act == "tanh":
            x = np.tanh(x)
        elif act == "relu":
            x = np.maximum(0.0, x)
    return int(x[1] > x[0]) if brain.get("decision") == "argmax" else int(x[0] > 0.0)


def simulate_multi(brains_dict, seed, max_frames=3500):
    rng = random.Random(seed)
    _, init_gap, init_spacing = difficulty_params(0)
    pipes = [
        {"x": 420.0, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + 2 * init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
    ]
    birds = {
        k: {"y": 280.0, "vy": 0.0, "alive": True, "score": 0, "prev_obs4": None, "trail": [], "died_frame": None, "particles": [], "jumped": False}
        for k in brains_dict
    }
    pipes_passed_total = 0
    ground_offset = cloud_offset = hill_offset = 0.0

    def get_obs4(by):
        p1 = next(p for p in pipes if p["x"] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS)
        if p1["x"] < WIDTH:
            return [by / HEIGHT, max(0.0, min(1.0, p1["x"] / WIDTH)), (p1["gap_y"] - p1["gap"] / 2.0) / HEIGHT, (p1["gap_y"] + p1["gap"] / 2.0) / HEIGHT]
        return [by / HEIGHT, 1.0, 0.0, 1.0]

    for k, b in birds.items():
        b["prev_obs4"] = list(get_obs4(b["y"]))

    history = []
    for f in range(max_frames):
        prev_map, actions = {}, {}
        for k, b in birds.items():
            if not b["alive"]:
                actions[k] = 0
                continue
            cur = get_obs4(b["y"])
            prev_map[k] = cur
            actions[k] = forward(brains_dict[k], cur + b["prev_obs4"])

        speed, next_gap, next_spacing = difficulty_params(pipes_passed_total)
        ground_offset = (ground_offset + speed) % 24.0
        cloud_offset = (cloud_offset + speed * 0.14) % (WIDTH + 160)
        hill_offset = (hill_offset + speed * 0.30) % (WIDTH + 200)

        for p in pipes:
            p["x"] -= speed
        if pipes[-1]["x"] < WIDTH - next_spacing + PIPE_WIDTH:
            pipes.append({"x": pipes[-1]["x"] + next_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": next_gap, "passed": False})
        if pipes[0]["x"] + PIPE_WIDTH < -20:
            pipes.pop(0)

        pipe_just_passed = False
        for p in pipes:
            if not p["passed"] and p["x"] + PIPE_WIDTH < BIRD_X:
                p["passed"] = True
                pipe_just_passed = True
                pipes_passed_total += 1

        events = {"jump": False, "score": False, "crash": []}
        alive_count = 0
        for k, b in birds.items():
            b["particles"] = [[pt[0] + pt[2], pt[1] + pt[3], pt[2], pt[3] + 0.35, pt[4] - 1] for pt in b["particles"] if pt[4] > 1]
            if not b["alive"]:
                continue
            b["jumped"] = bool(actions[k])
            if actions[k]:
                b["vy"] = JUMP_VELOCITY
                events["jump"] = True
            b["vy"] = min(b["vy"] + GRAVITY, MAX_VELOCITY)
            b["y"] += b["vy"]
            b["trail"].append((BIRD_X, b["y"]))
            if len(b["trail"]) > 18:
                b["trail"].pop(0)
            b["trail"] = [(tx - speed, ty) for tx, ty in b["trail"]]
            if pipe_just_passed:
                b["score"] += 1
                events["score"] = True

            dead = (b["y"] - BIRD_RADIUS <= 0 or b["y"] + BIRD_RADIUS >= GROUND_Y)
            if not dead:
                for p in pipes:
                    if BIRD_X + BIRD_RADIUS > p["x"] and BIRD_X - BIRD_RADIUS < p["x"] + PIPE_WIDTH:
                        if b["y"] - BIRD_RADIUS < p["gap_y"] - p["gap"] / 2.0 or b["y"] + BIRD_RADIUS > p["gap_y"] + p["gap"] / 2.0:
                            dead = True
                            break
            if dead:
                b["alive"] = False
                b["died_frame"] = f
                events["crash"].append(k)
                prng = random.Random(f * 31 + hash(k))
                for _ in range(24):
                    ang = prng.uniform(0, 2 * math.pi)
                    spd = prng.uniform(2.5, 8.5)
                    b["particles"].append([BIRD_X, b["y"], math.cos(ang) * spd, math.sin(ang) * spd - 2.2, prng.randint(15, 28)])
            else:
                alive_count += 1
                b["prev_obs4"] = prev_map[k]

        history.append({
            "frame": f, "speed": speed, "gap": next_gap,
            "ground_offset": ground_offset, "cloud_offset": cloud_offset, "hill_offset": hill_offset,
            "pipes": [(p["x"], p["gap_y"], p["gap"]) for p in pipes],
            "birds": {
                k: {
                    "y": b["y"], "vy": b["vy"], "alive": b["alive"], "score": b["score"],
                    "jumped": b["jumped"], "trail": list(b["trail"]),
                    "particles": [list(pt) for pt in b["particles"]], "died_frame": b["died_frame"],
                }
                for k, b in birds.items()
            },
            "events": events, "alive_count": alive_count,
        })
        if alive_count == 0 and f > max((b["died_frame"] or 0 for b in birds.values())) + 24:
            break
    return history


def render_game_canvas(snap, scale=1.92, show_labels=True, shake_px=(0, 0), flash_alpha=0.0):
    gw, gh = int(WIDTH * scale), int(HEIGHT * scale)
    img = Image.new("RGBA", (gw, gh), (112, 197, 206, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    sx = lambda v: int((v + shake_px[0]) * scale)
    sy = lambda v: int((v + shake_px[1]) * scale)
    s = scale

    for y0, y1, col in [(0, 140, (92, 180, 204)), (140, 280, (112, 197, 212)), (280, 420, (140, 214, 220)), (420, GROUND_Y, (172, 229, 224))]:
        draw.rectangle([0, int(y0 * s), gw, int(y1 * s)], fill=col)

    sun_x, sun_y = int(335 * s), int(78 * s)
    draw.ellipse([sun_x - int(48 * s), sun_y - int(48 * s), sun_x + int(48 * s), sun_y + int(48 * s)], fill=(255, 250, 215, 75))
    draw.ellipse([sun_x - int(22 * s), sun_y - int(22 * s), sun_x + int(22 * s), sun_y + int(22 * s)], fill=(255, 252, 228, 175))

    co = snap["cloud_offset"]
    for base_x, cy, sc in [(60, 90, 1.0), (220, 68, 0.85), (370, 118, 1.1), (500, 82, 0.9)]:
        cx = ((base_x - co) % (WIDTH + 160)) - 80
        draw.ellipse([sx(cx - 32 * sc), sy(cy - 14 * sc), sx(cx + 32 * sc), sy(cy + 14 * sc)], fill=(245, 252, 255, 210))
        draw.ellipse([sx(cx - 16 * sc), sy(cy - 22 * sc), sx(cx + 20 * sc), sy(cy + 10 * sc)], fill=(255, 255, 255, 230))

    ho = snap["hill_offset"]
    for hx_base, hr, hcol in [(60, 90, (124, 198, 148, 220)), (195, 115, (112, 188, 138, 220)), (340, 85, (124, 198, 148, 220)), (480, 105, (112, 188, 138, 220))]:
        hx = ((hx_base - ho) % (WIDTH + 200)) - 100
        draw.ellipse([sx(hx - hr), sy(GROUND_Y - hr * 0.55), sx(hx + hr), sy(GROUND_Y + hr * 0.6)], fill=hcol)

    for px, gap_y, gap in snap["pipes"]:
        top_h, bot_y = gap_y - gap / 2.0, gap_y + gap / 2.0
        for y0, y1 in [(0, top_h), (bot_y, GROUND_Y)]:
            if y1 <= y0:
                continue
            draw.rectangle([sx(px), sy(y0), sx(px + PIPE_WIDTH), sy(y1)], fill=(78, 182, 68), outline=(42, 104, 36), width=max(2, int(2 * s)))
            draw.rectangle([sx(px + 6), sy(y0 + 2), sx(px + 15), sy(y1 - 2)], fill=(124, 218, 108, 160))
            draw.rectangle([sx(px + PIPE_WIDTH - 10), sy(y0 + 2), sx(px + PIPE_WIDTH - 2), sy(y1 - 2)], fill=(54, 138, 46, 150))
        for cy0, cy1 in [(top_h - 22, top_h), (bot_y, bot_y + 22)]:
            draw.rectangle([sx(px - 4), sy(cy0), sx(px + PIPE_WIDTH + 4), sy(cy1)], fill=(94, 198, 82), outline=(42, 104, 36), width=max(2, int(2 * s)))
            draw.rectangle([sx(px + 2), sy(cy0 + 2), sx(px + 12), sy(cy1 - 2)], fill=(142, 232, 126, 160))

    draw.rectangle([0, sy(GROUND_Y), gw, gh], fill=(222, 216, 149))
    draw.rectangle([0, sy(GROUND_Y + 14), gw, sy(GROUND_Y + 20)], fill=(201, 192, 124))
    draw.rectangle([0, sy(GROUND_Y), gw, sy(GROUND_Y + 14)], fill=(115, 191, 46))
    go = snap["ground_offset"]
    for gx in range(-24, WIDTH + 36, 24):
        x0 = gx - go
        draw.line([(sx(x0), sy(GROUND_Y + 14)), (sx(x0 - 10), sy(GROUND_Y))], fill=(84, 152, 30), width=max(2, int(3 * s)))
        draw.polygon([(sx(x0 + 4), sy(GROUND_Y + 1)), (sx(x0 + 8), sy(GROUND_Y - 7)), (sx(x0 + 12), sy(GROUND_Y + 1))], fill=(96, 174, 38))
        draw.polygon([(sx(x0 + 10), sy(GROUND_Y + 1)), (sx(x0 + 15), sy(GROUND_Y - 5)), (sx(x0 + 18), sy(GROUND_Y + 1))], fill=(115, 191, 46))
    for gx in range(-24, WIDTH + 48, 48):
        x0 = gx - go
        draw.ellipse([sx(x0 + 8), sy(GROUND_Y + 28), sx(x0 + 15), sy(GROUND_Y + 33)], fill=(196, 186, 120))
        draw.ellipse([sx(x0 + 30), sy(GROUND_Y + 38), sx(x0 + 35), sy(GROUND_Y + 42)], fill=(196, 186, 120))

    for k, b in snap["birds"].items():
        col = COMPETITORS[k]["color"]
        if b["alive"] and len(b["trail"]) > 2:
            for idx in range(1, len(b["trail"])):
                p0, p1 = b["trail"][idx - 1], b["trail"][idx]
                alpha = int(175 * (idx / len(b["trail"])))
                draw.line([(sx(p0[0]), sy(p0[1])), (sx(p1[0]), sy(p1[1]))], fill=(col[0], col[1], col[2], alpha), width=max(2, int(3.5 * s)))
        for pt in b["particles"]:
            alpha = max(0, min(255, int(255 * (pt[4] / 26.0))))
            r = max(2, int(4.6 * s * (pt[4] / 26.0)))
            draw.ellipse([sx(pt[0]) - r, sy(pt[1]) - r, sx(pt[0]) + r, sy(pt[1]) + r], fill=(col[0], col[1], col[2], alpha))

    for k in ["ga", "dqn", "claude", "dqn15k"]:
        if k not in snap["birds"] or not snap["birds"][k]["alive"]:
            continue
        b = snap["birds"][k]
        meta = COMPETITORS[k]
        col, visor = meta["color"], meta["visor"]
        cx, cy = sx(BIRD_X), sy(b["y"])
        r = int(BIRD_RADIUS * s)

        draw.line([(cx - int(3 * s), cy - r), (cx - int(6 * s), cy - r - int(7 * s))], fill=(30, 35, 45), width=max(2, int(2 * s)))
        draw.ellipse([cx - int(9 * s), cy - r - int(10 * s), cx - int(3 * s), cy - r - int(4 * s)], fill=visor)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(24, 28, 36), width=max(2, int(2.2 * s)))
        draw.ellipse([cx - int(8 * s), cy - int(10 * s), cx + int(2 * s), cy - int(3 * s)], fill=(255, 255, 255, 85))
        draw.rounded_rectangle([cx + int(1 * s), cy - int(7 * s), cx + int(13 * s), cy + int(2 * s)], radius=int(3 * s), fill=(20, 26, 36), outline=visor, width=max(1, int(1.5 * s)))
        draw.ellipse([cx + int(6 * s), cy - int(5 * s), cx + int(11 * s), cy], fill=visor)
        wy = cy + (int(-3 * s) if b["jumped"] else int(3 * s))
        draw.ellipse([cx - int(11 * s), wy - int(4 * s), cx + int(1 * s), wy + int(5 * s)], fill=(min(255, col[0] + 35), min(255, col[1] + 35), min(255, col[2] + 35)), outline=(24, 28, 36), width=max(1, int(1.5 * s)))
        draw.polygon([(cx + r - int(2 * s), cy - int(1 * s)), (cx + r + int(8 * s), cy + int(3 * s)), (cx + r - int(2 * s), cy + int(7 * s))], fill=(245, 130, 40), outline=(24, 28, 36))

        if show_labels:
            tag = meta["name"]
            bbox = draw.textbbox((0, 0), tag, font=FONT_TAG)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = cx - tw // 2
            ty = cy - r - th - int(15 * s)
            draw.rounded_rectangle([tx - 7, ty - 3, tx + tw + 7, ty + th + 4], radius=7, fill=(15, 20, 28, 215), outline=col, width=2)
            draw.text((tx, ty - 2), tag, font=FONT_TAG, fill=C_WHITE)

    if flash_alpha > 0.01:
        draw.rectangle([0, 0, gw, gh], fill=(255, 255, 255, int(255 * flash_alpha)))
    return img.convert("RGB")


def draw_centered(draw, text, y, font, fill=C_WHITE, shadow=True, stroke_w=0):
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    w = bbox[2] - bbox[0]
    x = (VW - w) // 2
    if shadow and stroke_w == 0:
        draw.text((x + 3, y + 3), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=(0, 0, 0))


def draw_pill(draw, text, y, bg, border, fg=C_WHITE, font=FONT_BOLD):
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 24, 10
    x0, x1 = (VW - w) // 2 - pad_x, (VW + w) // 2 + pad_x
    draw.rounded_rectangle([x0, y, x1, y + h + pad_y * 2], radius=22, fill=bg, outline=border, width=3)
    draw.text((x0 + pad_x, y + pad_y - 2), text, font=font, fill=fg)


def draw_capcut_subtitle(draw, words, local_t, y_center=1265):
    """Render 3-word CapCut-style animated subtitle with active word pop in yellow/red."""
    if not words:
        return
    # Group words into chunks of 3
    chunks = [words[i : i + 3] for i in range(0, len(words), 3)]
    active_chunk = None
    for ch in chunks:
        if ch[0]["start"] - 0.08 <= local_t <= ch[-1]["end"] + 0.18:
            active_chunk = ch
            break
    if not active_chunk:
        return

    # Measure total line width
    gap = 18
    rendered = []
    total_w = 0
    for idx, w in enumerate(active_chunk):
        txt = w["word"].upper()
        is_now = (w["start"] - 0.05 <= local_t <= w["end"] + 0.08)
        clean_low = w["word"].strip(".,!?;:…").lower()
        if is_now:
            col = C_RED if clean_low in POWER_WORDS else C_YELLOW
        else:
            col = C_WHITE
        bb = draw.textbbox((0, 0), txt, font=FONT_SUB, stroke_width=6)
        tw = bb[2] - bb[0]
        rendered.append((txt, tw, col, is_now))
        total_w += tw + (gap if idx > 0 else 0)

    # Subtle dark pill behind subtitle for 100% readability over bright pipes/sky
    pad_x, pad_y = 26, 12
    x0 = (VW - total_w) // 2
    draw.rounded_rectangle([x0 - pad_x, y_center - 36 - pad_y, x0 + total_w + pad_x, y_center + 30 + pad_y], radius=18, fill=(10, 14, 22))
    cur_x = x0
    for txt, tw, col, is_now in rendered:
        dy = -5 if is_now else 0
        draw.text((cur_x, y_center - 34 + dy), txt, font=FONT_SUB, fill=col, stroke_width=6, stroke_fill=(0, 0, 0))
        cur_x += tw + gap


def read_wav_float(path):
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0


def build_audio(timeline, sfx_events, total_sec):
    n = int(SR * total_sec)
    music = np.zeros(n, dtype=np.float64)
    vo_track = np.zeros(n, dtype=np.float64)
    sfx_track = np.zeros(n, dtype=np.float64)

    # Punchy 132 BPM dark-tech synth beat
    step_dur = (60.0 / 132.0) / 2.0
    chords = [
        (196.0, [196.0, 233.08, 293.66, 392.0]),
        (155.56, [155.56, 196.0, 233.08, 311.13]),
        (233.08, [233.08, 293.66, 349.23, 466.16]),
        (174.61, [174.61, 220.0, 261.63, 349.23]),
    ]
    for st in range(int(total_sec / step_dur) + 1):
        i0 = int(st * step_dur * SR)
        i1 = min(n, int((st * step_dur + step_dur * 0.95) * SR))
        if i1 <= i0:
            break
        lt = np.arange(i1 - i0, dtype=np.float64) / SR
        bass_f, arp = chords[(st // 8) % 4]
        music[i0:i1] += 0.14 * (0.5 * np.sin(2 * math.pi * bass_f * 0.5 * lt) + 0.25 * np.sin(2 * math.pi * bass_f * lt)) * np.exp(-lt * 10.0)
        af = arp[st % 4] * (2.0 if (st % 8) >= 4 else 1.0)
        music[i0:i1] += 0.06 * np.sin(2 * math.pi * af * lt) * np.exp(-lt * 14.0)
        if st % 2 == 0:
            kl = min(n - i0, int(0.10 * SR))
            kt = np.arange(kl, dtype=np.float64) / SR
            kf = 125.0 * np.exp(-kt * 28.0) + 42.0
            music[i0:i0 + kl] += 0.18 * np.sin(2 * math.pi * np.cumsum(kf) / SR) * np.exp(-kt * 22.0)

    for seg in timeline:
        samples = read_wav_float(VO_DIR / f"{seg['id']}.wav")
        i0 = int((seg["start"] + 0.04) * SR)
        i1 = min(n, i0 + len(samples))
        if i1 > i0:
            vo_track[i0:i1] += samples[: i1 - i0]

    sfx_lib = {k: read_wav_float(SFX_DIR / f"{k}.wav") for k in ("whoosh", "pop", "impact", "coin", "fail", "jump") if (SFX_DIR / f"{k}.wav").exists()}

    def place_sfx(ev_t, key, gain):
        if key not in sfx_lib:
            return
        clip = sfx_lib[key]
        i0 = int(ev_t * SR)
        if i0 < 0 or i0 >= n:
            return
        i1 = min(n, i0 + len(clip))
        sfx_track[i0:i1] += gain * clip[: i1 - i0]

    # Immediate attention-grabbing pop at 0.02s + whoosh on every scene cut
    place_sfx(0.02, "pop", 0.30)
    for seg in timeline[1:]:
        place_sfx(max(0.0, seg["start"] - 0.12), "whoosh", 0.26)
        if seg["id"] in ("02_train", "06_outro"):
            place_sfx(seg["start"] + 0.12, "pop", 0.28)

    for ev_t, kind in sfx_events:
        if kind == "jump":
            place_sfx(ev_t, "jump", 0.10)
        elif kind == "score":
            place_sfx(ev_t, "coin", 0.20)
        elif kind == "crash":
            place_sfx(ev_t, "impact", 0.45)
        elif kind == "fail_buzz":
            place_sfx(ev_t, "fail", 0.34)

    mix = music * 0.25 + sfx_track * 0.88 + vo_track * 1.18
    fade_n = int(0.5 * SR)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    mix = np.tanh(mix * 1.05) * 0.92
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def generate_cover(snap_explosion):
    """Generate a high-CTR 9:16 TikTok & YouTube Shorts cover image."""
    cov = Image.new("RGB", (VW, VH), C_BG)
    gimg = render_game_canvas(snap_explosion, scale=2.25, show_labels=True)
    gx = (VW - gimg.width) // 2
    gy = 330
    d = ImageDraw.Draw(cov)
    d.rounded_rectangle([gx - 8, gy - 8, gx + gimg.width + 8, gy + gimg.height + 8], radius=24, fill=C_RED)
    cov.paste(gimg, (gx, gy))
    d = ImageDraw.Draw(cov)

    draw_centered(d, "15 000 PARTIES", 115, FONT_COVER_BIG, C_YELLOW, stroke_w=8)
    draw_centered(d, "VS CLAUDE", 215, FONT_COVER_BIG, C_WHITE, stroke_w=8)
    draw_pill(d, "MON PROPRE JEU A TRICHÉ ?!", 1365, (127, 29, 29), C_YELLOW, C_WHITE, FONT_H2)
    cov.save(OUT_COVER)
    print(f"Saved 9:16 cover: {OUT_COVER}")


def main():
    brains = {k: json.loads(v["path"].read_text()) for k, v in COMPETITORS.items()}
    metrics_15k = json.loads((EXPORTS / "dqn_15k_metrics.json").read_text())["history"]
    vo_meta = json.loads((VO_DIR / "meta.json").read_text())

    order = ["01_hook", "02_train", "03_map202", "04_map505", "05_mystery", "06_outro"]
    pads = {"01_hook": 0.12, "02_train": 0.15, "03_map202": 0.25, "04_map505": 0.20, "05_mystery": 0.30, "06_outro": 0.0}
    prelim = sum(vo_meta[k]["duration"] + pads[k] for k in order)
    if prelim < 61.2:
        extra = 61.6 - prelim
        pads["03_map202"] += extra * 0.45
        pads["05_mystery"] += extra * 0.40
        pads["02_train"] += extra * 0.15

    timeline = []
    cur_t = 0.0
    for k in order:
        dur = vo_meta[k]["duration"] + pads[k]
        timeline.append({"id": k, "start": cur_t, "end": cur_t + dur, "dur": dur, "words": vo_meta[k]["words"]})
        cur_t += dur
    total_sec = cur_t
    total_frames = int(math.ceil(total_sec * FPS))
    print(f"V3 CHOC FR Timeline: {total_sec:.2f}s ({total_frames} frames)")
    for s in timeline:
        print(f"  {s['id']:11s} | {s['start']:5.2f}s -> {s['end']:5.2f}s ({s['dur']:.2f}s)")

    sim_202 = simulate_multi({"claude": brains["claude"], "dqn15k": brains["dqn15k"]}, seed=202, max_frames=2500)
    sim_505 = simulate_multi({"claude": brains["claude"], "dqn15k": brains["dqn15k"]}, seed=505, max_frames=2000)
    sim_808 = simulate_multi({"claude": brains["claude"], "dqn": brains["dqn"], "dqn15k": brains["dqn15k"]}, seed=808, max_frames=2000)

    claude_die_202 = sim_202[-1]["birds"]["claude"]["died_frame"] or 400
    # Explosion happens at t = 0.40s of the hook! (Anti-0:01 swipe!)
    hook_start = max(0, claude_die_202 - 14)
    generate_cover(sim_202[min(len(sim_202) - 1, claude_die_202 + 4)])

    SCALE = 1.92
    GX = (VW - int(WIDTH * SCALE)) // 2
    GY = 268

    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{VW}x{VH}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        str(OUT_DIR / "_v3_video_only.mp4"),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    sfx_events = []
    prev_seg_id = None
    prev_sim_idx = -1

    def paste_game(canvas, snap, show_labels=True, shake=(0, 0), flash=0.0):
        gimg = render_game_canvas(snap, scale=SCALE, show_labels=show_labels, shake_px=shake, flash_alpha=flash)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([GX - 5, GY - 5, GX + gimg.width + 5, GY + gimg.height + 5], radius=20, fill=C_BORDER)
        canvas.paste(gimg, (GX, GY))

    def emit_sfx(sec, snap, is_new_seg, cur_idx, prev_idx, fail_buzz=False):
        if is_new_seg or cur_idx == prev_idx:
            return
        if snap["events"]["crash"]:
            sfx_events.append((sec, "crash"))
            if fail_buzz:
                sfx_events.append((sec + 0.08, "fail_buzz"))
        elif snap["events"]["score"]:
            sfx_events.append((sec, "score"))
        elif snap["events"]["jump"] and (cur_idx % 3 == 0):
            sfx_events.append((sec, "jump"))

    for f in range(total_frames):
        sec = f / FPS
        seg = next((s for s in timeline if s["start"] <= sec < s["end"]), timeline[-1])
        seg_id = seg["id"]
        local_t = sec - seg["start"]
        local_f = int(local_t * FPS)
        is_new_seg = (seg_id != prev_seg_id)
        if is_new_seg:
            prev_seg_id = seg_id
            prev_sim_idx = -1

        canvas = Image.new("RGB", (VW, VH), C_BG)
        draw = ImageDraw.Draw(canvas)

        if seg_id == "01_hook":
            span = min(420, len(sim_202) - 1 - hook_start)
            idx = min(len(sim_202) - 1, hook_start + int((local_t / max(0.1, seg["dur"])) * span))
            snap = sim_202[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 1), idx, prev_sim_idx, fail_buzz=True)
            prev_sim_idx = idx
            since_boom = idx - claude_die_202
            shake = (random.randint(-9, 9), random.randint(-9, 9)) if (0 <= since_boom < 9 and local_f > 1) else (0, 0)
            flash = max(0.0, 0.42 - since_boom * 0.07) if (0 <= since_boom < 6 and local_f > 1) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "CLAUDE S'EST FAIT HUMILIER ?", 114, FONT_H1, C_RED, stroke_w=4)
            draw_centered(draw, "15 000 parties de Deep RL • Mon jeu a triché !", 184, FONT_BOLD, C_YELLOW)
            draw_pill(draw, "LA REVANCHE  •  15 000 PARTIES", 1438, (74, 20, 56), COMPETITORS["dqn15k"]["color"], C_WHITE, FONT_BOLD)

        elif seg_id == "02_train":
            prog = min(1.0, local_t / max(0.1, seg["dur"] - 0.4))
            draw_centered(draw, "15 000 PARTIES DE DEEP RL", 135, FONT_H1, C_WHITE)
            draw_centered(draw, "Rollback anti-oubli • Objectif : détruire Claude", 206, FONT_BOLD, COMPETITORS["dqn15k"]["color"])

            cx0, cy0, cx1, cy1 = 80, 275, VW - 100, 960
            draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=24, fill=C_PANEL, outline=C_BORDER, width=3)
            px0, py0, px1, py1 = cx0 + 75, cy0 + 55, cx1 - 45, cy1 - 75
            for yv in [0, 5, 10, 15, 20, 25]:
                yy = int(py1 - (yv / 26.0) * (py1 - py0))
                draw.line([(px0, yy), (px1, yy)], fill=(38, 45, 58), width=2)
                draw.text((cx0 + 18, yy - 12), str(yv), font=FONT_TINY, fill=C_MUTED)
            y_cl = int(py1 - (20.9 / 26.0) * (py1 - py0))
            for xx in range(px0, px1, 22):
                draw.line([(xx, y_cl), (min(px1, xx + 12), y_cl)], fill=COMPETITORS["claude"]["color"], width=4)
            draw.text((px0 + 12, y_cl - 30), "Claude (1 prompt) : 20.9", font=FONT_SMALL, fill=COMPETITORS["claude"]["color"])

            n_pts = max(2, int(prog * len(metrics_15k)))
            best_so_far = 16.6
            pts_val, pts_best = [], []
            for i in range(n_pts):
                h = metrics_15k[i]
                ep, vm = h["episode"], h["val_mean"]
                if vm > best_so_far:
                    best_so_far = vm
                xx = int(px0 + ((ep - 1750) / (15000 - 1750)) * (px1 - px0))
                pts_val.append((xx, int(py1 - (min(26.0, vm) / 26.0) * (py1 - py0))))
                pts_best.append((xx, int(py1 - (min(26.0, best_so_far) / 26.0) * (py1 - py0))))
            if len(pts_val) >= 2:
                draw.line(pts_val, fill=(139, 92, 246), width=3)
                draw.line(pts_best, fill=COMPETITORS["dqn15k"]["color"], width=6)
                lx, ly = pts_best[-1]
                draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=C_YELLOW, outline=C_WHITE, width=3)

            cur_ep = metrics_15k[min(len(metrics_15k) - 1, n_pts - 1)]["episode"]
            kpis = [
                ("PARTIES", f"{cur_ep:,}".replace(",", " "), C_WHITE),
                ("RECORD VAL.", f"{best_so_far:.1f} moy.", COMPETITORS["dqn15k"]["color"]),
                ("MAX VAL.", "31 tuyaux", C_YELLOW),
            ]
            kw = 285
            kx0 = (VW - (kw * 3 + 20 * 2)) // 2
            for i, (lbl, val, col) in enumerate(kpis):
                bx = kx0 + i * (kw + 20)
                draw.rounded_rectangle([bx, 995, bx + kw, 1140], radius=18, fill=C_PANEL, outline=C_BORDER, width=3)
                draw.text((bx + 22, 1012), lbl, font=FONT_TINY, fill=C_MUTED)
                draw.text((bx + 22, 1058), val, font=FONT_H3, fill=col)

        elif seg_id == "03_map202":
            total_2 = len(sim_202) - 1
            u = min(1.0, local_t / max(0.1, seg["dur"] - 0.8))
            idx = min(total_2, int((u ** 1.35) * total_2))
            snap = sim_202[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx, fail_buzz=("claude" in snap["events"]["crash"]))
            prev_sim_idx = idx
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (snap["events"]["crash"] and local_f > 2) else (0, 0)
            flash = 0.25 if (snap["events"]["crash"] and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "ROUND 1  •  PARCOURS 202", 114, FONT_H2, C_WHITE)
            for i, k in enumerate(["dqn15k", "claude"]):
                b = snap["birds"][k]
                col = COMPETITORS[k]["color"]
                x0 = 175 + i * 380
                bg = (24, 30, 40) if b["alive"] else (55, 20, 24)
                draw.rounded_rectangle([x0, 178, x0 + 350, 250], radius=14, fill=bg, outline=col if b["alive"] else C_RED, width=3)
                st = f"{b['score']} tuyaux" if b["alive"] else f"EXPLOSÉ ({b['score']})"
                draw.text((x0 + 18, 188), COMPETITORS[k]["name"], font=FONT_TINY, fill=col)
                draw.text((x0 + 18, 214), st, font=FONT_BOLD, fill=C_WHITE if b["alive"] else (248, 113, 113))

            if snap["alive_count"] == 0:
                draw_pill(draw, "DQN 15k ÉCRASE CLAUDE : 28 À 9 !", 1438, (74, 20, 56), C_GREEN, C_WHITE, FONT_H3)
            else:
                draw_pill(draw, f"DQN 15k : {snap['birds']['dqn15k']['score']}   vs   Claude : {snap['birds']['claude']['score']}", 1438, C_PANEL, COMPETITORS["dqn15k"]["color"], C_WHITE, FONT_H3)

        elif seg_id == "04_map505":
            total_5 = len(sim_505) - 1
            u = min(1.0, local_t / max(0.1, seg["dur"] - 0.7))
            idx = min(total_5, int((u ** 1.35) * total_5))
            snap = sim_505[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx, fail_buzz=("dqn15k" in snap["events"]["crash"]))
            prev_sim_idx = idx
            shake = (random.randint(-8, 8), random.randint(-8, 8)) if (snap["events"]["crash"] and local_f > 2) else (0, 0)
            flash = 0.30 if (snap["events"]["crash"] and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "ROUND 2  •  LA HONTE (MAP 505)", 114, FONT_H2, C_RED)
            for i, k in enumerate(["dqn15k", "claude"]):
                b = snap["birds"][k]
                col = COMPETITORS[k]["color"]
                x0 = 175 + i * 380
                bg = (24, 30, 40) if b["alive"] else (55, 20, 24)
                draw.rounded_rectangle([x0, 178, x0 + 350, 250], radius=14, fill=bg, outline=col if b["alive"] else C_RED, width=3)
                st = f"{b['score']} tuyaux" if b["alive"] else f"CRASH ({b['score']})"
                draw.text((x0 + 18, 188), COMPETITORS[k]["name"], font=FONT_TINY, fill=col)
                draw.text((x0 + 18, 214), st, font=FONT_BOLD, fill=C_WHITE if b["alive"] else (248, 113, 113))

            if not snap["birds"]["dqn15k"]["alive"]:
                draw_pill(draw, "15 000 PARTIES POUR FAIRE... 1 !", 1438, (69, 18, 24), C_RED, C_WHITE, FONT_H3)
            else:
                draw_pill(draw, "Parcours 505...", 1438, C_PANEL, C_BORDER, C_WHITE, FONT_BOLD)

        elif seg_id == "05_mystery":
            total_8 = len(sim_808) - 1
            u = min(1.0, local_t / max(0.1, seg["dur"] - 1.2))
            idx = min(total_8, int((u ** 1.30) * total_8))
            snap = sim_808[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx)
            prev_sim_idx = idx
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (snap["events"]["crash"] and local_f > 2) else (0, 0)
            flash = 0.28 if (snap["events"]["crash"] and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "MON PROPRE JEU TRICHE ?!", 114, FONT_H2, C_YELLOW)
            for i, k in enumerate(["claude", "dqn", "dqn15k"]):
                b = snap["birds"][k]
                col = COMPETITORS[k]["color"]
                x0 = 115 + i * 288
                bg = (24, 30, 40) if b["alive"] else (55, 20, 24)
                draw.rounded_rectangle([x0, 178, x0 + 272, 250], radius=12, fill=bg, outline=col if b["alive"] else C_RED, width=3)
                st = f"{b['score']}" if b["alive"] else f"MORT ({b['score']})"
                draw.text((x0 + 14, 186), COMPETITORS[k]["name"], font=FONT_TINY, fill=col)
                draw.text((x0 + 14, 214), st, font=FONT_SMALL, fill=C_WHITE if b["alive"] else (248, 113, 113))

            if snap["alive_count"] == 0:
                draw_pill(draw, "3/3 MORTS AU TUYAU 21  •  MURS IMPOSSIBLES", 1438, (69, 18, 24), C_YELLOW, C_WHITE, FONT_SMALL)
            else:
                lead = max(b["score"] for b in snap["birds"].values())
                draw_pill(draw, f"PARCOURS 808  •  3/3 AU TUYAU {lead}", 1438, C_PANEL, C_YELLOW, C_WHITE, FONT_BOLD)

        else:
            ease = 1.0 - (1.0 - min(1.0, local_t / 0.8)) ** 3
            draw_centered(draw, "VERDICT • 10 PARCOURS", 135, FONT_H1, C_WHITE)
            draw_centered(draw, "Moyenne de tuyaux passés (maps inédites)", 206, FONT_BOLD, C_MUTED)

            rows = [
                ("1ER", "claude", "Claude (1 prompt • 21 param.)",       20.9, "43 max"),
                ("2E",  "dqn",    "Mon DQN (1 750 ep • 4 866 p.)",       18.9, "26 max"),
                ("3E",  "dqn15k", "Mon DQN (15 000 ep • 20.3 hors 505)", 18.4, "28 max"),
                ("4E",  "ga",     "Mon GA (35 gén. • 161 param.)",       16.2, "22 max"),
            ]
            y_start = 280
            row_h = 200
            for idx_r, (rank, key, title, mean_v, sub) in enumerate(rows):
                y = y_start + idx_r * row_h
                col = COMPETITORS[key]["color"]
                draw.rounded_rectangle([70, y, VW - 110, y + 172], radius=22, fill=C_PANEL, outline=col, width=3)
                draw.text((98, y + 20), rank, font=FONT_H3, fill=C_YELLOW if idx_r == 0 else C_MUTED)
                draw.text((192, y + 22), title, font=FONT_SMALL, fill=C_WHITE)

                bx0, bx1 = 98, VW - 285
                by0, by1 = y + 90, y + 132
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=(15, 20, 28))
                bw = int((bx1 - bx0) * min(1.0, mean_v / 22.0) * ease)
                if bw > 10:
                    draw.rounded_rectangle([bx0, by0, bx0 + bw, by1], radius=12, fill=col)

                draw.text((VW - 260, y + 76), f"{mean_v * ease:.1f}", font=FONT_H2, fill=C_WHITE)
                draw.text((VW - 260, y + 124), sub, font=FONT_TINY, fill=C_MUTED)

            draw_pill(draw, "Génie ou chance ? Dis-le en comm !", 1110, (74, 20, 56), C_YELLOW, C_WHITE, FONT_H3)
            draw_centered(draw, "virgilebausset.github.io (LIEN EN BIO)", 1385, FONT_BOLD, C_YELLOW)

        # Render CapCut-style dynamic word-by-word subtitles in Safe Zone!
        sub_y = 1270 if seg_id != "06_outro" else 1280
        draw_capcut_subtitle(draw, seg["words"], local_t, y_center=sub_y)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    print("V3 Choc video done. Mixing audio with Openverse Real SFX + -14 LUFS mastering...")
    build_audio(timeline, sfx_events, total_sec)
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-i", str(OUT_DIR / "_v3_video_only.mp4"),
        "-i", str(OUT_WAV),
        "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5:LRA=9", "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (OUT_DIR / "_v3_video_only.mp4").unlink(missing_ok=True)
    OUT_WAV.unlink(missing_ok=True)
    print(f"DONE V3 CHOC! {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MB, {total_sec:.2f}s)")


if __name__ == "__main__":
    main()
