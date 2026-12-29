#!/usr/bin/env python3
"""
Generate a 62-second 1080x1920 30 FPS TikTok video:
  "ChatGPT vs Gemini vs Claude vs My Trained AI (Flappy Bird)"
Uses 100% real runs on the exact V3 Fair 2-Frame Vision progressive-difficulty engine.
Includes upgraded Flappy Bird visuals (scrolling grass tufts, parallax hills/clouds,
sun glow, glossy pipes, death particles, screen shake, flash) + upbeat synth music + SFX.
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
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "tiktok_llm_battle_62s.mp4"
OUT_WAV = OUT_DIR / "_llm_battle_audio.wav"

# Video settings
VW, VH = 1080, 1920
FPS = 30
TOTAL_SEC = 62.0
TOTAL_FRAMES = int(TOTAL_SEC * FPS)

# Exact Flappy Bird V3 engine constants
WIDTH, HEIGHT, GROUND_Y = 400, 600, 550
BIRD_X, BIRD_RADIUS = 90.0, 14.0
GRAVITY, JUMP_VELOCITY, MAX_VELOCITY = 0.5, -8.5, 12.0
PIPE_WIDTH = 60.0
BASE_PIPE_GAP, MIN_PIPE_GAP = 145.0, 96.0
BASE_PIPE_SPEED, MAX_PIPE_SPEED = 3.2, 6.2
BASE_PIPE_SPACING, MIN_PIPE_SPACING = 220.0, 160.0
GAP_MIN_Y, GAP_MAX_Y = 140.0, 410.0

# Colors
C_BG = (13, 17, 23)
C_PANEL = (22, 27, 34)
C_BORDER = (48, 54, 61)
C_WHITE = (245, 247, 250)
C_MUTED = (148, 163, 184)
C_YELLOW = (250, 204, 21)

COMPETITORS = {
    "claude":  {"name": "Claude",  "color": (217, 119, 87),  "visor": (255, 230, 190), "path": EXPORTS / "llm_challenge/claude_brain.json"},
    "dqn":     {"name": "My DQN",  "color": (139, 92, 246),  "visor": (221, 214, 254), "path": EXPORTS / "dqn_best_brain.json"},
    "ga":      {"name": "My GA",   "color": (6, 182, 212),   "visor": (207, 250, 254), "path": EXPORTS / "ga_best_brain.json"},
    "gemini":  {"name": "Gemini",  "color": (59, 130, 246),  "visor": (219, 234, 254), "path": EXPORTS / "llm_challenge/gemini_brain.json"},
    "chatgpt": {"name": "ChatGPT", "color": (16, 163, 127),  "visor": (209, 250, 229), "path": EXPORTS / "llm_challenge/chatgpt_brain.json"},
}


def load_font(size, bold=True):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H1 = load_font(62, True)
FONT_H2 = load_font(44, True)
FONT_H3 = load_font(34, True)
FONT_BODY = load_font(28, False)
FONT_BOLD = load_font(28, True)
FONT_SMALL = load_font(22, True)
FONT_TINY = load_font(18, True)
FONT_SCORE = load_font(76, True)
FONT_TAG = load_font(20, True)


def difficulty_params(score):
    return (
        min(MAX_PIPE_SPEED, BASE_PIPE_SPEED + score * 0.055),
        max(MIN_PIPE_GAP, BASE_PIPE_GAP - score * 0.9),
        max(MIN_PIPE_SPACING, BASE_PIPE_SPACING - score * 1.0),
    )


def forward(brain, obs):
    x = np.asarray(obs, dtype=np.float64)
    for layer in brain["layers"]:
        W = np.asarray(layer["W"], dtype=np.float64)
        b = np.asarray(layer["b"], dtype=np.float64)
        x = x @ W + b
        act = layer.get("activation", "linear")
        if act == "tanh":
            x = np.tanh(x)
        elif act == "relu":
            x = np.maximum(0.0, x)
    if brain.get("decision", "threshold") == "argmax":
        return int(x[1] > x[0])
    return int(x[0] > 0.0)


def simulate_multi(brains_dict, seed, max_frames=4000):
    """Simulate multiple brains simultaneously on the exact same pipe sequence."""
    rng = random.Random(seed)
    speed, init_gap, init_spacing = difficulty_params(0)
    pipes = [
        {"x": 420.0, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + 2 * init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
    ]

    birds = {}
    for k in brains_dict:
        birds[k] = {
            "y": 280.0,
            "vy": 0.0,
            "alive": True,
            "score": 0,
            "prev_obs4": None,
            "trail": [],
            "died_frame": None,
            "particles": [],
            "jumped": False,
        }

    pipes_passed_total = 0
    ground_offset = 0.0
    cloud_offset = 0.0
    hill_offset = 0.0

    def get_obs4(by):
        p1 = next(p for p in pipes if p["x"] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS)
        if p1["x"] < WIDTH:
            return [
                by / HEIGHT,
                max(0.0, min(1.0, p1["x"] / WIDTH)),
                (p1["gap_y"] - p1["gap"] / 2.0) / HEIGHT,
                (p1["gap_y"] + p1["gap"] / 2.0) / HEIGHT,
            ]
        return [by / HEIGHT, 1.0, 0.0, 1.0]

    for k, b in birds.items():
        c = get_obs4(b["y"])
        b["prev_obs4"] = list(c)

    history = []
    for f in range(max_frames):
        # Decide actions
        prev_map = {}
        actions = {}
        for k, b in birds.items():
            if not b["alive"]:
                actions[k] = 0
                continue
            cur = get_obs4(b["y"])
            obs8 = cur + b["prev_obs4"]
            prev_map[k] = cur
            actions[k] = forward(brains_dict[k], obs8)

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
            # Update death particles
            new_p = []
            for pt in b["particles"]:
                pt[0] += pt[2]
                pt[1] += pt[3]
                pt[3] += 0.35
                pt[4] -= 1
                if pt[4] > 0:
                    new_p.append(pt)
            b["particles"] = new_p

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
            # Shift trail x back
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
                for _ in range(18):
                    ang = prng.uniform(0, 2 * math.pi)
                    spd = prng.uniform(2.0, 7.5)
                    b["particles"].append([BIRD_X, b["y"], math.cos(ang) * spd, math.sin(ang) * spd - 2.0, prng.randint(14, 26)])
            else:
                alive_count += 1
                b["prev_obs4"] = prev_map[k]

        snap = {
            "frame": f,
            "speed": speed,
            "gap": next_gap,
            "ground_offset": ground_offset,
            "cloud_offset": cloud_offset,
            "hill_offset": hill_offset,
            "pipes": [(p["x"], p["gap_y"], p["gap"]) for p in pipes],
            "birds": {
                k: {
                    "y": b["y"],
                    "vy": b["vy"],
                    "alive": b["alive"],
                    "score": b["score"],
                    "jumped": b["jumped"],
                    "trail": list(b["trail"]),
                    "particles": [list(pt) for pt in b["particles"]],
                    "died_frame": b["died_frame"],
                }
                for k, b in birds.items()
            },
            "events": events,
            "alive_count": alive_count,
        }
        history.append(snap)
        if alive_count == 0 and f > max((b["died_frame"] or 0 for b in birds.values())) + 24:
            break
    return history


def render_game_canvas(snap, scale=2.2, show_labels=True, shake_px=(0, 0), flash_alpha=0.0):
    """Render upgraded Flappy Bird frame at (WIDTH*scale, HEIGHT*scale)."""
    gw, gh = int(WIDTH * scale), int(HEIGHT * scale)
    img = Image.new("RGBA", (gw, gh), (112, 197, 206, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    sx = lambda v: int((v + shake_px[0]) * scale)
    sy = lambda v: int((v + shake_px[1]) * scale)
    s = scale

    # Smooth sky gradient bands
    bands = [
        (0, 140, (92, 180, 204)),
        (140, 280, (112, 197, 212)),
        (280, 420, (140, 214, 220)),
        (420, GROUND_Y, (172, 229, 224)),
    ]
    for y0, y1, col in bands:
        draw.rectangle([0, int(y0 * s), gw, int(y1 * s)], fill=col)

    # Soft sun glow
    sun_x, sun_y = int(335 * s), int(78 * s)
    draw.ellipse([sun_x - int(48 * s), sun_y - int(48 * s), sun_x + int(48 * s), sun_y + int(48 * s)], fill=(255, 250, 215, 75))
    draw.ellipse([sun_x - int(22 * s), sun_y - int(22 * s), sun_x + int(22 * s), sun_y + int(22 * s)], fill=(255, 252, 228, 175))

    # Parallax clouds
    co = snap["cloud_offset"]
    for base_x, cy, sc in [(60, 90, 1.0), (220, 68, 0.85), (370, 118, 1.1), (500, 82, 0.9)]:
        cx = ((base_x - co) % (WIDTH + 160)) - 80
        draw.ellipse([sx(cx - 32 * sc), sy(cy - 14 * sc), sx(cx + 32 * sc), sy(cy + 14 * sc)], fill=(245, 252, 255, 210))
        draw.ellipse([sx(cx - 16 * sc), sy(cy - 22 * sc), sx(cx + 20 * sc), sy(cy + 10 * sc)], fill=(255, 255, 255, 230))

    # Distant parallax rolling hills
    ho = snap["hill_offset"]
    for hx_base, hr, hcol in [(60, 90, (124, 198, 148, 220)), (195, 115, (112, 188, 138, 220)), (340, 85, (124, 198, 148, 220)), (480, 105, (112, 188, 138, 220))]:
        hx = ((hx_base - ho) % (WIDTH + 200)) - 100
        draw.ellipse([sx(hx - hr), sy(GROUND_Y - hr * 0.55), sx(hx + hr), sy(GROUND_Y + hr * 0.6)], fill=hcol)

    # Glossy Pipes
    for px, gap_y, gap in snap["pipes"]:
        top_h = gap_y - gap / 2.0
        bot_y = gap_y + gap / 2.0
        # Main bodies
        for y0, y1 in [(0, top_h), (bot_y, GROUND_Y)]:
            if y1 <= y0:
                continue
            draw.rectangle([sx(px), sy(y0), sx(px + PIPE_WIDTH), sy(y1)], fill=(78, 182, 68), outline=(42, 104, 36), width=max(2, int(2 * s)))
            # Specular highlight
            draw.rectangle([sx(px + 6), sy(y0 + 2), sx(px + 15), sy(y1 - 2)], fill=(124, 218, 108, 160))
            # Right shadow
            draw.rectangle([sx(px + PIPE_WIDTH - 10), sy(y0 + 2), sx(px + PIPE_WIDTH - 2), sy(y1 - 2)], fill=(54, 138, 46, 150))
        # Caps
        for cy0, cy1 in [(top_h - 22, top_h), (bot_y, bot_y + 22)]:
            draw.rectangle([sx(px - 4), sy(cy0), sx(px + PIPE_WIDTH + 4), sy(cy1)], fill=(94, 198, 82), outline=(42, 104, 36), width=max(2, int(2 * s)))
            draw.rectangle([sx(px + 2), sy(cy0 + 2), sx(px + 12), sy(cy1 - 2)], fill=(142, 232, 126, 160))

    # Ground + scrolling grass tufts
    draw.rectangle([0, sy(GROUND_Y), gw, gh], fill=(222, 216, 149))
    draw.rectangle([0, sy(GROUND_Y + 14), gw, sy(GROUND_Y + 20)], fill=(201, 192, 124))
    draw.rectangle([0, sy(GROUND_Y), gw, sy(GROUND_Y + 14)], fill=(115, 191, 46))
    go = snap["ground_offset"]
    for gx in range(-24, WIDTH + 36, 24):
        x0 = gx - go
        draw.line([(sx(x0), sy(GROUND_Y + 14)), (sx(x0 - 10), sy(GROUND_Y))], fill=(84, 152, 30), width=max(2, int(3 * s)))
        # Cute grass tufts sticking slightly above the ground edge
        draw.polygon([
            (sx(x0 + 4), sy(GROUND_Y + 1)),
            (sx(x0 + 8), sy(GROUND_Y - 7)),
            (sx(x0 + 12), sy(GROUND_Y + 1)),
        ], fill=(96, 174, 38))
        draw.polygon([
            (sx(x0 + 10), sy(GROUND_Y + 1)),
            (sx(x0 + 15), sy(GROUND_Y - 5)),
            (sx(x0 + 18), sy(GROUND_Y + 1)),
        ], fill=(115, 191, 46))
    # Subtle pebbles in dirt
    for gx in range(-24, WIDTH + 48, 48):
        x0 = gx - go
        draw.ellipse([sx(x0 + 8), sy(GROUND_Y + 28), sx(x0 + 15), sy(GROUND_Y + 33)], fill=(196, 186, 120))
        draw.ellipse([sx(x0 + 30), sy(GROUND_Y + 38), sx(x0 + 35), sy(GROUND_Y + 42)], fill=(196, 186, 120))

    # Trails & particles first
    for k, b in snap["birds"].items():
        col = COMPETITORS[k]["color"]
        if b["alive"] and len(b["trail"]) > 2:
            for idx in range(1, len(b["trail"])):
                p0, p1 = b["trail"][idx - 1], b["trail"][idx]
                alpha = int(170 * (idx / len(b["trail"])))
                draw.line([(sx(p0[0]), sy(p0[1])), (sx(p1[0]), sy(p1[1]))], fill=(col[0], col[1], col[2], alpha), width=max(2, int(3.5 * s)))
        for pt in b["particles"]:
            alpha = max(0, min(255, int(255 * (pt[4] / 24.0))))
            r = max(2, int(4.2 * s * (pt[4] / 24.0)))
            draw.ellipse([sx(pt[0]) - r, sy(pt[1]) - r, sx(pt[0]) + r, sy(pt[1]) + r], fill=(col[0], col[1], col[2], alpha))

    # Draw alive robo-birds (ordered so Claude/DQN are on top if overlapping)
    order = ["chatgpt", "gemini", "ga", "dqn", "claude"]
    for k in order:
        if k not in snap["birds"]:
            continue
        b = snap["birds"][k]
        if not b["alive"]:
            continue
        meta = COMPETITORS[k]
        col = meta["color"]
        visor = meta["visor"]
        cx, cy = sx(BIRD_X), sy(b["y"])
        r = int(BIRD_RADIUS * s)

        # Antenna
        draw.line([(cx - int(3 * s), cy - r), (cx - int(6 * s), cy - r - int(7 * s))], fill=(30, 35, 45), width=max(2, int(2 * s)))
        draw.ellipse([cx - int(9 * s), cy - r - int(10 * s), cx - int(3 * s), cy - r - int(4 * s)], fill=visor)

        # Body
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(24, 28, 36), width=max(2, int(2.2 * s)))
        # Metallic highlight
        draw.ellipse([cx - int(8 * s), cy - int(10 * s), cx + int(2 * s), cy - int(3 * s)], fill=(255, 255, 255, 85))
        # Robotic visor
        draw.rounded_rectangle([cx + int(1 * s), cy - int(7 * s), cx + int(13 * s), cy + int(2 * s)], radius=int(3 * s), fill=(20, 26, 36), outline=visor, width=max(1, int(1.5 * s)))
        draw.ellipse([cx + int(6 * s), cy - int(5 * s), cx + int(11 * s), cy], fill=visor)
        # Wing (flaps on jump)
        wy = cy + (int(-3 * s) if b["jumped"] else int(3 * s))
        draw.ellipse([cx - int(11 * s), wy - int(4 * s), cx + int(1 * s), wy + int(5 * s)], fill=(min(255, col[0] + 35), min(255, col[1] + 35), min(255, col[2] + 35)), outline=(24, 28, 36), width=max(1, int(1.5 * s)))
        # Beak
        draw.polygon([(cx + r - int(2 * s), cy - int(1 * s)), (cx + r + int(8 * s), cy + int(3 * s)), (cx + r - int(2 * s), cy + int(7 * s))], fill=(245, 130, 40), outline=(24, 28, 36))

        # Floating tag
        if show_labels:
            tag = meta["name"]
            bbox = draw.textbbox((0, 0), tag, font=FONT_TAG)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = cx - tw // 2
            ty = cy - r - th - int(16 * s)
            draw.rounded_rectangle([tx - 8, ty - 4, tx + tw + 8, ty + th + 4], radius=8, fill=(15, 20, 28, 210), outline=col, width=2)
            draw.text((tx, ty - 2), tag, font=FONT_TAG, fill=C_WHITE)

    if flash_alpha > 0.01:
        draw.rectangle([0, 0, gw, gh], fill=(255, 255, 255, int(255 * flash_alpha)))

    return img.convert("RGB")


def draw_centered(draw, text, y, font, fill=C_WHITE, shadow=True):
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    x = (VW - w) // 2
    if shadow:
        draw.text((x + 3, y + 3), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)
    return w


def draw_pill(draw, text, y, bg, border, fg=C_WHITE, font=FONT_BOLD):
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 26, 12
    x0 = (VW - w) // 2 - pad_x
    x1 = (VW + w) // 2 + pad_x
    draw.rounded_rectangle([x0, y, x1, y + h + pad_y * 2], radius=24, fill=bg, outline=border, width=3)
    draw.text((x0 + pad_x, y + pad_y - 2), text, font=font, fill=fg)


def build_audio(sfx_events, total_sec):
    """Synthesize a crisp 126 BPM upbeat synth track + game SFX."""
    sr = 44100
    n = int(sr * total_sec)
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros(n, dtype=np.float64)

    bpm = 126.0
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 2.0  # 8th notes

    # Driving bassline progression (Am - F - C - G)
    chords = [
        (220.0, [220.0, 261.63, 329.63, 440.0]),  # Am
        (174.61, [174.61, 220.0, 261.63, 349.23]),  # F
        (261.63, [261.63, 329.63, 392.0, 523.25]),  # C
        (196.0, [196.0, 246.94, 293.66, 392.0]),  # G
    ]
    num_steps = int(total_sec / step_dur) + 1
    for st in range(num_steps):
        t0 = st * step_dur
        i0 = int(t0 * sr)
        i1 = min(n, int((t0 + step_dur * 0.95) * sr))
        if i1 <= i0:
            break
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        bar = (st // 8) % 4
        bass_f, arp = chords[bar]

        # Punchy bass on every 8th
        env_b = np.exp(-lt * 10.0)
        bass_wave = 0.5 * np.sin(2 * math.pi * (bass_f * 0.5) * lt) + 0.25 * np.sin(2 * math.pi * bass_f * lt)
        mix[i0:i1] += 0.16 * bass_wave * env_b

        # Clean plucky arpeggio
        af = arp[st % 4] * (2.0 if (st % 8) >= 4 else 1.0)
        env_a = np.exp(-lt * 14.0)
        arp_wave = np.sin(2 * math.pi * af * lt) + 0.3 * np.sin(4 * math.pi * af * lt)
        mix[i0:i1] += 0.08 * arp_wave * env_a

        # Kick on beats (even steps)
        if st % 2 == 0:
            kl = min(n - i0, int(0.11 * sr))
            kt = np.arange(kl, dtype=np.float64) / sr
            kf = 125.0 * np.exp(-kt * 28.0) + 42.0
            kick = np.sin(2 * math.pi * np.cumsum(kf) / sr) * np.exp(-kt * 22.0)
            mix[i0:i0 + kl] += 0.22 * kick

        # Crisp hi-hat on offbeats
        if st % 2 == 1:
            hl = min(n - i0, int(0.04 * sr))
            ht = np.arange(hl, dtype=np.float64) / sr
            rng_n = np.random.default_rng(st)
            hat = rng_n.uniform(-1, 1, hl) * np.exp(-ht * 85.0)
            mix[i0:i0 + hl] += 0.045 * hat

    # Add game SFX
    for ev_t, kind in sfx_events:
        i0 = int(ev_t * sr)
        if i0 < 0 or i0 >= n:
            continue
        if kind == "jump":
            dur = min(n - i0, int(0.065 * sr))
            lt = np.arange(dur, dtype=np.float64) / sr
            f = 340.0 + 380.0 * (lt / 0.065)
            sig = np.sin(2 * math.pi * np.cumsum(f) / sr) * np.exp(-lt * 32.0)
            mix[i0:i0 + dur] += 0.10 * sig
        elif kind == "score":
            dur = min(n - i0, int(0.14 * sr))
            lt = np.arange(dur, dtype=np.float64) / sr
            f = np.where(lt < 0.055, 880.0, 1174.66)
            sig = np.sin(2 * math.pi * f * lt) * np.exp(-lt * 16.0)
            mix[i0:i0 + dur] += 0.18 * sig
        elif kind == "crash":
            dur = min(n - i0, int(0.24 * sr))
            lt = np.arange(dur, dtype=np.float64) / sr
            rng_c = np.random.default_rng(i0)
            noise = rng_c.uniform(-1, 1, dur) * np.exp(-lt * 18.0)
            thud = np.sin(2 * math.pi * (110.0 * np.exp(-lt * 12.0)) * lt) * np.exp(-lt * 14.0)
            mix[i0:i0 + dur] += 0.28 * (0.6 * thud + 0.4 * noise)

    # Fade out last 1.2s
    fade_n = int(1.2 * sr)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    # Soft clip & normalize
    mix = np.tanh(mix * 1.15) * 0.88
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    brains = {k: json.loads(v["path"].read_text()) for k, v in COMPETITORS.items()}
    bench = json.loads((EXPORTS / "llm_challenge/benchmark_results.json").read_text())["results"]

    print("Simulating real runs...")
    sim_hook = simulate_multi(brains, seed=404, max_frames=300)
    sim_chatgpt = simulate_multi({"chatgpt": brains["chatgpt"]}, seed=404, max_frames=200)
    sim_gemini = simulate_multi({"gemini": brains["gemini"]}, seed=404, max_frames=200)
    sim_claude = simulate_multi({"claude": brains["claude"]}, seed=404, max_frames=2500)
    sim_race = simulate_multi(brains, seed=505, max_frames=2000)

    print(f"Claude seed 404 frames: {len(sim_claude)}, final score: {sim_claude[-1]['birds']['claude']['score']}")
    print(f"5-way race seed 505 frames: {len(sim_race)}, DQN score: {sim_race[-1]['birds']['dqn']['score']}, Claude: {sim_race[-1]['birds']['claude']['score']}, GA: {sim_race[-1]['birds']['ga']['score']}")

    # Pre-plan SFX list during frame generation
    sfx_events = []

    # Start ffmpeg pipe
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{VW}x{VH}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        str(OUT_DIR / "_video_only.mp4"),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    SCALE = 2.2  # 400*2.2 = 880, 600*2.2 = 1320
    GX = (VW - int(WIDTH * SCALE)) // 2  # 100
    GY = 310

    def paste_game(canvas, snap, show_labels=True, shake=(0, 0), flash=0.0):
        gimg = render_game_canvas(snap, scale=SCALE, show_labels=show_labels, shake_px=shake, flash_alpha=flash)
        # Frame border
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle([GX - 6, GY - 6, GX + gimg.width + 6, GY + gimg.height + 6], radius=22, fill=C_BORDER)
        canvas.paste(gimg, (GX, GY))

    def record_sfx(sec, snap, prev_idx, cur_idx):
        if cur_idx != prev_idx:
            if snap["events"]["crash"]:
                sfx_events.append((sec, "crash"))
            elif snap["events"]["score"]:
                sfx_events.append((sec, "score"))
            elif snap["events"]["jump"] and (cur_idx % 2 == 0):
                sfx_events.append((sec, "jump"))

    prev_sim_idx = -1
    for f in range(TOTAL_FRAMES):
        sec = f / FPS
        canvas = Image.new("RGB", (VW, VH), C_BG)
        draw = ImageDraw.Draw(canvas)

        # ------------------------------------------------------------------
        # SEGMENT 1: 0.0 - 5.5s | HOOK
        # ------------------------------------------------------------------
        if sec < 5.5:
            local_t = sec
            idx = min(len(sim_hook) - 1, int(local_t * 28))
            snap = sim_hook[idx]
            record_sfx(sec, snap, prev_sim_idx, idx)
            prev_sim_idx = idx
            shake = (random.randint(-6, 6), random.randint(-6, 6)) if snap["events"]["crash"] else (0, 0)
            flash = 0.35 if snap["events"]["crash"] else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "ChatGPT vs Gemini vs Claude", 80, FONT_H1, C_WHITE)
            draw_centered(draw, "Can an LLM beat my Flappy Bird AI", 162, FONT_H3, C_YELLOW)
            draw_pill(draw, "1 PROMPT • ZERO TRAINING • RAW WEIGHTS", 224, (30, 41, 59), C_YELLOW, C_WHITE, FONT_SMALL)

            draw_pill(draw, "Same physics. Same unseen pipes.", 1685, C_PANEL, C_BORDER, C_MUTED, FONT_BOLD)

        # ------------------------------------------------------------------
        # SEGMENT 2: 5.5 - 12.5s | ROUND 1: CHATGPT
        # ------------------------------------------------------------------
        elif sec < 12.5:
            local_t = sec - 5.5
            # Run at 0.8x speed so the dive is readable, then hold on crash
            idx = min(len(sim_chatgpt) - 1, int(local_t * 24))
            snap = sim_chatgpt[idx]
            record_sfx(sec, snap, prev_sim_idx, idx)
            prev_sim_idx = idx
            crashed = not snap["birds"]["chatgpt"]["alive"]
            df = snap["birds"]["chatgpt"]["died_frame"] or 999
            since = idx - df
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (0 <= since < 6) else (0, 0)
            flash = max(0.0, 0.45 - since * 0.09) if (0 <= since < 6) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_pill(draw, "ROUND 1 / 3  •  CHATGPT (41 PARAMS)", 72, (12, 54, 44), COMPETITORS["chatgpt"]["color"], C_WHITE, FONT_H3)
            draw_centered(draw, 'Prompted for neural weights...', 168, FONT_H3, C_MUTED)
            draw_centered(draw, 'Output:  W = [[0.0, 0.0, 0.0, 0.0], ...]', 226, FONT_BOLD, (110, 231, 183))

            if crashed:
                draw_pill(draw, "SCORE: 0  —  Never jumped once!", 1675, (69, 18, 24), (239, 68, 68), C_WHITE, FONT_H3)
                draw_centered(draw, "Even after a 2nd try, it kept all weights at 0.0", 1765, FONT_BODY, C_MUTED)
            else:
                draw_pill(draw, "SCORE: 0", 1685, C_PANEL, C_BORDER, C_WHITE, FONT_H2)

        # ------------------------------------------------------------------
        # SEGMENT 3: 12.5 - 19.5s | ROUND 2: GEMINI
        # ------------------------------------------------------------------
        elif sec < 19.5:
            local_t = sec - 12.5
            idx = min(len(sim_gemini) - 1, int(local_t * 24))
            snap = sim_gemini[idx]
            record_sfx(sec, snap, prev_sim_idx, idx)
            prev_sim_idx = idx
            crashed = not snap["birds"]["gemini"]["alive"]
            df = snap["birds"]["gemini"]["died_frame"] or 999
            since = idx - df
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (0 <= since < 6) else (0, 0)
            flash = max(0.0, 0.45 - since * 0.09) if (0 <= since < 6) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_pill(draw, "ROUND 2 / 3  •  GEMINI (9 PARAMS)", 72, (20, 40, 82), COMPETITORS["gemini"]["color"], C_WHITE, FONT_H3)
            draw_centered(draw, "Calculated real physics weights:", 168, FONT_H3, C_MUTED)
            draw_centered(draw, "2·y - y_prev - 0.35·top - 1.65·bot + 0.058", 226, FONT_BOLD, (147, 197, 253))

            if crashed:
                draw_pill(draw, "SCORE: 0  —  Scaling bug (-2.0 vs -1.0)", 1675, (69, 18, 24), (239, 68, 68), C_WHITE, FONT_H3)
                draw_centered(draw, "Output stayed negative -> instant nose-dive", 1765, FONT_BODY, C_MUTED)
            else:
                draw_pill(draw, "SCORE: 0", 1685, C_PANEL, C_BORDER, C_WHITE, FONT_H2)

        # ------------------------------------------------------------------
        # SEGMENT 4: 19.5 - 37.5s | ROUND 3: CLAUDE (THE 43-PIPE RUN!)
        # ------------------------------------------------------------------
        elif sec < 37.5:
            local_t = sec - 19.5
            # Map 18 seconds cleanly across Claude's entire 43-pipe run (~1920 frames -> ~106 fps playback, faster in middle)
            total_c = len(sim_claude) - 1
            # Slight ease: start normal speed (1.5s), then fast-forward, slow down near crash
            prog = min(1.0, local_t / 16.5)
            idx = min(total_c, int(prog * total_c))
            snap = sim_claude[idx]
            record_sfx(sec, snap, prev_sim_idx, idx)
            prev_sim_idx = idx
            cb = snap["birds"]["claude"]
            crashed = not cb["alive"]
            df = cb["died_frame"] or 99999
            since = idx - df
            shake = (random.randint(-8, 8), random.randint(-8, 8)) if (0 <= since < 14) else (0, 0)
            flash = max(0.0, 0.5 - since * 0.05) if (0 <= since < 14) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_pill(draw, "ROUND 3 / 3  •  CLAUDE (21 PARAMS)", 72, (74, 34, 22), COMPETITORS["claude"]["color"], C_WHITE, FONT_H3)
            draw_centered(draw, "Built a 2-neuron ReLU switch by hand", 168, FONT_H3, C_YELLOW)
            draw_centered(draw, f"Speed: {snap['speed']:.1f} px/f   •   Pipe Gap: {int(snap['gap'])} px", 226, FONT_BOLD, C_MUTED)

            # Live big score overlay inside top of game
            draw_centered(draw, str(cb["score"]), GY + 24, FONT_SCORE, C_WHITE)

            if crashed:
                draw_pill(draw, f"CLAUDE SCORED {cb['score']} PIPES  (0 TRAINING!)", 1675, (74, 34, 22), C_YELLOW, C_WHITE, FONT_H3)
                draw_centered(draw, "Wait... did 1 prompt just beat my trained AI?", 1765, FONT_BODY, C_YELLOW)
            else:
                draw_pill(draw, f"LIVE SCORE: {cb['score']}   •   ZERO TRAINING", 1685, C_PANEL, COMPETITORS["claude"]["color"], C_WHITE, FONT_H3)

        # ------------------------------------------------------------------
        # SEGMENT 5: 37.5 - 53.5s | 5-WAY SIMULTANEOUS BOSS RACE (SEED 505)
        # ------------------------------------------------------------------
        elif sec < 53.5:
            local_t = sec - 37.5
            total_r = len(sim_race) - 1
            prog = min(1.0, local_t / 14.5)
            idx = min(total_r, int(prog * total_r))
            snap = sim_race[idx]
            record_sfx(sec, snap, prev_sim_idx, idx)
            prev_sim_idx = idx

            shake = (random.randint(-6, 6), random.randint(-6, 6)) if snap["events"]["crash"] else (0, 0)
            flash = 0.25 if snap["events"]["crash"] else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_centered(draw, "FINAL SHOWDOWN", 66, FONT_H1, C_WHITE)
            draw_centered(draw, "3 LLMs vs My GA & Double DQN (Seed 505)", 142, FONT_H3, C_YELLOW)

            # Compact live status pills across top
            keys = ["claude", "dqn", "ga", "gemini", "chatgpt"]
            pw = 192
            start_x = (VW - (pw * 5 + 12 * 4)) // 2
            for i, k in enumerate(keys):
                b = snap["birds"][k]
                col = COMPETITORS[k]["color"]
                x0 = start_x + i * (pw + 12)
                bg = (24, 30, 40) if b["alive"] else (45, 20, 24)
                bd = col if b["alive"] else (120, 50, 55)
                draw.rounded_rectangle([x0, 204, x0 + pw, 282], radius=14, fill=bg, outline=bd, width=3)
                lbl = COMPETITORS[k]["name"]
                draw.text((x0 + 14, 212), lbl, font=FONT_TINY, fill=col if b["alive"] else C_MUTED)
                sc_txt = f"{b['score']}" if b["alive"] else f"OUT ({b['score']})"
                draw.text((x0 + 14, 242), sc_txt, font=FONT_SMALL, fill=C_WHITE if b["alive"] else (248, 113, 113))

            if snap["alive_count"] == 0:
                draw_pill(draw, "SEED 505 WINNER: MY DQN (26 PIPES)!", 1675, (46, 28, 84), COMPETITORS["dqn"]["color"], C_WHITE, FONT_H3)
                draw_centered(draw, "Now let's check the 10-seed average...", 1765, FONT_BODY, C_MUTED)
            else:
                best_sc = max(b["score"] for b in snap["birds"].values())
                draw_pill(draw, f"ALIVE: {snap['alive_count']} / 5   •   LEAD: {best_sc} PIPES", 1685, C_PANEL, C_BORDER, C_WHITE, FONT_H3)

        # ------------------------------------------------------------------
        # SEGMENT 6: 53.5 - 62.0s | FINAL 10-SEED LEADERBOARD + CTA
        # ------------------------------------------------------------------
        else:
            local_t = sec - 53.5
            anim = min(1.0, local_t / 1.4)
            # Smooth ease-out
            ease = 1.0 - (1.0 - anim) ** 3

            draw_centered(draw, "10-SEED BENCHMARK", 150, FONT_H1, C_WHITE)
            draw_centered(draw, "Average pipes cleared on 10 unseen maps", 232, FONT_H3, C_MUTED)

            rows = [
                ("1ST", "claude",  "Claude (0-shot • 21 params)",    bench["claude"]["mean"],  bench["claude"]["max"]),
                ("2ND", "dqn",     "My DQN (1,750 ep • 4,866 p.)",   bench["dqn"]["mean"],     bench["dqn"]["max"]),
                ("3RD", "ga",      "My GA (35 gen • 161 params)",    bench["ga"]["mean"],      bench["ga"]["max"]),
                ("4TH", "gemini",  "Gemini (0-shot • 9 params)",     bench["gemini"]["mean"],  bench["gemini"]["max"]),
                ("5TH", "chatgpt", "ChatGPT (0-shot • 41 params)",   bench["chatgpt"]["mean"], bench["chatgpt"]["max"]),
            ]

            y_start = 360
            row_h = 195
            max_val = 22.0
            for idx_r, (rank, key, title, mean_v, max_v) in enumerate(rows):
                y = y_start + idx_r * row_h
                col = COMPETITORS[key]["color"]
                draw.rounded_rectangle([70, y, VW - 70, y + 165], radius=22, fill=C_PANEL, outline=col if idx_r < 3 else C_BORDER, width=3)
                # Rank badge
                draw.text((100, y + 22), rank, font=FONT_H3, fill=C_YELLOW if idx_r == 0 else C_MUTED)
                draw.text((200, y + 24), title, font=FONT_BOLD, fill=C_WHITE)

                # Animated bar
                bar_x0, bar_x1 = 100, VW - 260
                bar_y0, bar_y1 = y + 92, y + 132
                draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=12, fill=(15, 20, 28))
                bw = int((bar_x1 - bar_x0) * min(1.0, (mean_v / max_val)) * ease)
                if bw > 10:
                    draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + bw, bar_y1], radius=12, fill=col)

                # Score text
                val_txt = f"{mean_v * ease:.1f}"
                draw.text((VW - 235, y + 78), val_txt, font=FONT_H2, fill=C_WHITE)
                draw.text((VW - 235, y + 128), f"max {max_v}", font=FONT_TINY, fill=C_MUTED)

            # Bottom CTA
            draw_pill(draw, "Play & test all 5 AIs on my website", 1420, (30, 41, 59), C_YELLOW, C_WHITE, FONT_H3)
            draw_centered(draw, "virgilebausset.github.io  (link in bio)", 1520, FONT_H3, C_YELLOW)
            draw_centered(draw, "Which AI surprised you the most? Comment below!", 1600, FONT_BODY, C_MUTED)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    print("Video stream rendered. Synthesizing audio...")

    build_audio(sfx_events, TOTAL_SEC)
    print("Muxing audio + video...")
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-i", str(OUT_DIR / "_video_only.mp4"),
        "-i", str(OUT_WAV),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Clean temp files
    (OUT_DIR / "_video_only.mp4").unlink(missing_ok=True)
    OUT_WAV.unlink(missing_ok=True)

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! Saved {OUT_MP4} ({size_mb:.2f} MB, {TOTAL_SEC:.1f}s)")


if __name__ == "__main__":
    main()
