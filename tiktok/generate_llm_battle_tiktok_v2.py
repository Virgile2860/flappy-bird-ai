#!/usr/bin/env python3
"""
Generate TikTok V2 (>60s, ~62s, 1080x1920, 30 FPS):
  "ChatGPT is officially useless — Claude beat my trained AI in 1 prompt"
Improvements over V1:
  - Fast, energetic English voiceover synced frame-accurately to 8 action-packed beats
  - Zero dead air / zero frozen crash screens (ChatGPT does a 2nd-try nose-dive replay!)
  - Fixed 0:06 white flash bug (explicitly guarded on segment entry)
  - Progressive speed-up on Claude's 43-pipe run (1x -> 1.6x -> 2.6x)
  - Added 2nd 5-way Boss Rematch (Seed 404) so 62s is 100% pure action
  - Short 3.2s outro for max retention + pause/replay loop
  - 100% TikTok Safe Zones (all text/CTA strictly above y=1505, above bottom 20%)
  - Classic Flappy Bird SFX (flap, B5->E6 score ding, crash thud, dry fail buzzer) + ducked synth beat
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
VO_DIR = Path("/Users/virgile/.gemini/antigravity/brain/a56ce1a1-bd59-415a-a65d-d205b5870762/scratch/llm_v2_62s_vo")
OUT_MP4 = OUT_DIR / "tiktok_llm_battle_v2_62s.mp4"
OUT_WAV = OUT_DIR / "_llm_v2_audio.wav"

VW, VH = 1080, 1920
FPS = 30
SR = 44100

# Exact Flappy Bird V3 engine constants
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

COMPETITORS = {
    "claude":  {"name": "Claude",  "color": (217, 119, 87),  "visor": (255, 230, 190), "path": EXPORTS / "llm_challenge/claude_brain.json"},
    "dqn":     {"name": "My DQN",  "color": (139, 92, 246),  "visor": (221, 214, 254), "path": EXPORTS / "dqn_best_brain.json"},
    "ga":      {"name": "My GA",   "color": (6, 182, 212),   "visor": (207, 250, 254), "path": EXPORTS / "ga_best_brain.json"},
    "gemini":  {"name": "Gemini",  "color": (59, 130, 246),  "visor": (219, 234, 254), "path": EXPORTS / "llm_challenge/gemini_brain.json"},
    "chatgpt": {"name": "ChatGPT", "color": (16, 163, 127),  "visor": (209, 250, 229), "path": EXPORTS / "llm_challenge/chatgpt_brain.json"},
}


def load_font(size, bold=True):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H1 = load_font(56, True)
FONT_H2 = load_font(42, True)
FONT_H3 = load_font(32, True)
FONT_BOLD = load_font(28, True)
FONT_BODY = load_font(25, False)
FONT_SMALL = load_font(22, True)
FONT_TINY = load_font(18, True)
FONT_SCORE = load_font(74, True)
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


def simulate_multi(brains_dict, seed, max_frames=3500):
    rng = random.Random(seed)
    speed, init_gap, init_spacing = difficulty_params(0)
    pipes = [
        {"x": 420.0, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
        {"x": 420.0 + 2 * init_spacing, "gap_y": rng.uniform(GAP_MIN_Y, GAP_MAX_Y), "gap": init_gap, "passed": False},
    ]
    birds = {
        k: {
            "y": 280.0, "vy": 0.0, "alive": True, "score": 0,
            "prev_obs4": None, "trail": [], "died_frame": None,
            "particles": [], "jumped": False,
        }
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
                for _ in range(20):
                    ang = prng.uniform(0, 2 * math.pi)
                    spd = prng.uniform(2.5, 8.0)
                    b["particles"].append([BIRD_X, b["y"], math.cos(ang) * spd, math.sin(ang) * spd - 2.2, prng.randint(14, 26)])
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
        if alive_count == 0 and f > max((b["died_frame"] or 0 for b in birds.values())) + 22:
            break
    return history


def render_game_canvas(snap, scale=1.92, show_labels=True, show_sightline=False, shake_px=(0, 0), flash_alpha=0.0):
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

    if show_sightline:
        alive_b = next((b for b in snap["birds"].values() if b["alive"]), None)
        upcoming = [p for p in snap["pipes"] if p[0] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS]
        if alive_b and upcoming and upcoming[0][0] < WIDTH:
            px, gy, gap = upcoming[0]
            draw.line([(sx(BIRD_X), sy(alive_b["y"])), (sx(px), sy(gy - gap / 2.0))], fill=(250, 204, 21, 210), width=max(2, int(2 * s)))
            draw.line([(sx(BIRD_X), sy(alive_b["y"])), (sx(px), sy(gy + gap / 2.0))], fill=(250, 204, 21, 210), width=max(2, int(2 * s)))
            draw.line([(sx(BIRD_X), sy(alive_b["y"])), (sx(px), sy(alive_b["y"]))], fill=(255, 255, 255, 150), width=max(1, int(1.5 * s)))

    for k, b in snap["birds"].items():
        col = COMPETITORS[k]["color"]
        if b["alive"] and len(b["trail"]) > 2:
            for idx in range(1, len(b["trail"])):
                p0, p1 = b["trail"][idx - 1], b["trail"][idx]
                alpha = int(175 * (idx / len(b["trail"])))
                draw.line([(sx(p0[0]), sy(p0[1])), (sx(p1[0]), sy(p1[1]))], fill=(col[0], col[1], col[2], alpha), width=max(2, int(3.5 * s)))
        for pt in b["particles"]:
            alpha = max(0, min(255, int(255 * (pt[4] / 24.0))))
            r = max(2, int(4.4 * s * (pt[4] / 24.0)))
            draw.ellipse([sx(pt[0]) - r, sy(pt[1]) - r, sx(pt[0]) + r, sy(pt[1]) + r], fill=(col[0], col[1], col[2], alpha))

    for k in ["chatgpt", "gemini", "ga", "dqn", "claude"]:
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


def draw_centered(draw, text, y, font, fill=C_WHITE, shadow=True):
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    x = (VW - w) // 2
    if shadow:
        draw.text((x + 3, y + 3), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def draw_pill(draw, text, y, bg, border, fg=C_WHITE, font=FONT_BOLD):
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 24, 10
    x0, x1 = (VW - w) // 2 - pad_x, (VW + w) // 2 + pad_x
    draw.rounded_rectangle([x0, y, x1, y + h + pad_y * 2], radius=22, fill=bg, outline=border, width=3)
    draw.text((x0 + pad_x, y + pad_y - 2), text, font=font, fill=fg)


def read_wav_float(path):
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0


def build_audio(timeline, sfx_events, total_sec):
    n = int(SR * total_sec)
    music = np.zeros(n, dtype=np.float64)
    vo_track = np.zeros(n, dtype=np.float64)
    sfx_track = np.zeros(n, dtype=np.float64)

    # 1. Upbeat 126 BPM synth beat (ducked under voice)
    step_dur = (60.0 / 126.0) / 2.0
    chords = [
        (220.0, [220.0, 261.63, 329.63, 440.0]),
        (174.61, [174.61, 220.0, 261.63, 349.23]),
        (261.63, [261.63, 329.63, 392.0, 523.25]),
        (196.0, [196.0, 246.94, 293.66, 392.0]),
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
            kf = 120.0 * np.exp(-kt * 28.0) + 42.0
            music[i0:i0 + kl] += 0.18 * np.sin(2 * math.pi * np.cumsum(kf) / SR) * np.exp(-kt * 22.0)

    # 2. Place voiceover clips
    for seg in timeline:
        samples = read_wav_float(VO_DIR / f"{seg['id']}.wav")
        i0 = int((seg["start"] + 0.05) * SR)
        i1 = min(n, i0 + len(samples))
        if i1 > i0:
            vo_track[i0:i1] += samples[: i1 - i0]

    # 3. Classic Flappy Bird SFX + Dry Fail Buzzer
    for ev_t, kind in sfx_events:
        i0 = int(ev_t * SR)
        if i0 < 0 or i0 >= n:
            continue
        if kind == "jump":
            dur = min(n - i0, int(0.06 * SR))
            lt = np.arange(dur, dtype=np.float64) / SR
            f = 280.0 + 460.0 * (lt / 0.06)
            sfx_track[i0:i0 + dur] += 0.12 * np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-lt * 34.0)
        elif kind == "score":
            # Classic Flappy Bird B5 (987.77 Hz) -> E6 (1318.51 Hz) coin chime!
            dur = min(n - i0, int(0.16 * SR))
            lt = np.arange(dur, dtype=np.float64) / SR
            f = np.where(lt < 0.055, 987.77, 1318.51)
            sig = (np.sin(2 * math.pi * f * lt) + 0.25 * np.sin(4 * math.pi * f * lt)) * np.exp(-lt * 15.0)
            sfx_track[i0:i0 + dur] += 0.20 * sig
        elif kind == "crash":
            dur = min(n - i0, int(0.22 * SR))
            lt = np.arange(dur, dtype=np.float64) / SR
            rng_c = np.random.default_rng(i0)
            noise = rng_c.uniform(-1, 1, dur) * np.exp(-lt * 20.0)
            thud = np.sin(2 * math.pi * (120.0 * np.exp(-lt * 14.0)) * lt) * np.exp(-lt * 15.0)
            sfx_track[i0:i0 + dur] += 0.34 * (0.65 * thud + 0.35 * noise)
        elif kind == "fail_buzz":
            # Dry comedic fail buzzer (descending buzzy tone)
            dur = min(n - i0, int(0.32 * SR))
            lt = np.arange(dur, dtype=np.float64) / SR
            f = 155.0 - 45.0 * (lt / 0.32)
            phase = 2 * math.pi * np.cumsum(f) / SR
            buzz = (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase)) * np.exp(-lt * 4.5)
            sfx_track[i0:i0 + dur] += 0.24 * buzz

    # Duck music cleanly under voiceover
    mix = music * 0.28 + sfx_track * 0.85 + vo_track * 1.12
    fade_n = int(0.6 * SR)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    mix = np.tanh(mix * 1.05) * 0.92
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def main():
    brains = {k: json.loads(v["path"].read_text()) for k, v in COMPETITORS.items()}
    bench = json.loads((EXPORTS / "llm_challenge/benchmark_results.json").read_text())["results"]
    vo_durs = json.loads((VO_DIR / "durations.json").read_text())

    # Build tight, zero-dead-air timeline directly from voiceover durations, ensuring total ~61.5-63s (>60s!)
    order = ["01_hook", "02_setup", "03_chatgpt", "04_gemini", "05_claude", "06_race505", "07_race404", "08_outro"]
    raw_vo_total = sum(vo_durs[k] for k in order)
    # Small breathing pad per cut (keep outro strictly <= 3.5s!)
    pads = {
        "01_hook": 0.15, "02_setup": 0.15, "03_chatgpt": 0.25, "04_gemini": 0.25,
        "05_claude": 0.45, "06_race505": 0.40, "07_race404": 0.40, "08_outro": 0.0,
    }
    # If total is slightly under 61.2s, add tiny extra action time to Claude & Race404 (NEVER to dead screens or outro!)
    prelim_total = sum(vo_durs[k] + pads[k] for k in order)
    if prelim_total < 61.2:
        extra = 61.5 - prelim_total
        pads["05_claude"] += extra * 0.45
        pads["06_race505"] += extra * 0.25
        pads["07_race404"] += extra * 0.30

    timeline = []
    cur_t = 0.0
    for k in order:
        dur = vo_durs[k] + pads[k]
        # Cap outro tightly if needed (VO is ~5s -> keep outro tight to VO, zero frozen overhang!)
        timeline.append({"id": k, "start": cur_t, "end": cur_t + dur, "dur": dur})
        cur_t += dur
    total_sec = cur_t
    total_frames = int(math.ceil(total_sec * FPS))
    print(f"Timeline built: {total_sec:.2f}s ({total_frames} frames)")
    for s in timeline:
        print(f"  {s['id']:11s} | {s['start']:5.2f}s -> {s['end']:5.2f}s ({s['dur']:.2f}s)")

    # Run exact physics simulations
    sim_chatgpt = simulate_multi({"chatgpt": brains["chatgpt"]}, seed=404, max_frames=120)
    sim_gemini = simulate_multi({"gemini": brains["gemini"]}, seed=404, max_frames=120)
    sim_claude = simulate_multi({"claude": brains["claude"]}, seed=404, max_frames=2500)
    sim_race505 = simulate_multi(brains, seed=505, max_frames=2000)
    sim_race404 = simulate_multi(brains, seed=404, max_frames=2500)

    # Find Claude high-speed frames (score >= 34) for the shock hook!
    hook_start_idx = next((i for i, sn in enumerate(sim_claude) if sn["birds"]["claude"]["score"] >= 34), len(sim_claude) - 300)

    # Layout constants — 100% inside TikTok Safe Zones (y in [115, 1505])
    SCALE = 1.92  # 768 x 1152
    GX = (VW - int(WIDTH * SCALE)) // 2  # 156
    GY = 268  # bottom of game = 1420 (well above y=1536 bottom 20%!)

    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{VW}x{VH}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        str(OUT_DIR / "_v2_video_only.mp4"),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    sfx_events = []
    prev_seg_id = None
    prev_sim_idx = -1

    def paste_game(canvas, snap, show_labels=True, show_sightline=False, shake=(0, 0), flash=0.0):
        gimg = render_game_canvas(snap, scale=SCALE, show_labels=show_labels, show_sightline=show_sightline, shake_px=shake, flash_alpha=flash)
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

        # ------------------------------------------------------------------
        # 01_hook: Shock headline + Claude smashing high-speed pipes 34->43!
        # ------------------------------------------------------------------
        if seg_id == "01_hook":
            span = len(sim_claude) - 1 - hook_start_idx
            idx = min(len(sim_claude) - 1, hook_start_idx + int((local_t / max(0.1, seg["dur"])) * span))
            snap = sim_claude[idx]
            emit_sfx(sec, snap, is_new_seg, idx, prev_sim_idx)
            prev_sim_idx = idx
            paste_game(canvas, snap, show_labels=True)

            draw_centered(draw, "ChatGPT is officially useless.", 118, FONT_H1, C_RED)
            draw_centered(draw, "Claude beat my trained AI in 1 prompt.", 192, FONT_H3, C_YELLOW)
            draw_centered(draw, str(snap["birds"]["claude"]["score"]), GY + 18, FONT_SCORE, C_WHITE)
            draw_pill(draw, "ZERO TRAINING  •  21 PARAMETERS ONLY", 1438, (74, 34, 22), C_YELLOW, C_WHITE, FONT_BOLD)

        # ------------------------------------------------------------------
        # 02_setup: Fair 8-input vision with sightlines
        # ------------------------------------------------------------------
        elif seg_id == "02_setup":
            idx = min(len(sim_claude) - 1, 60 + int(local_t * 42))
            snap = sim_claude[idx]
            emit_sfx(sec, snap, is_new_seg, idx, prev_sim_idx)
            prev_sim_idx = idx
            paste_game(canvas, snap, show_labels=True, show_sightline=True)

            draw_pill(draw, "THE CHALLENGE  •  FAIR VISION RULES", 118, (30, 41, 59), C_YELLOW, C_WHITE, FONT_H3)
            draw_centered(draw, "Same physics. 8 screen numbers. 1 prompt.", 198, FONT_H3, C_WHITE)
            draw_pill(draw, "ChatGPT  vs  Gemini  vs  Claude", 1438, C_PANEL, C_BORDER, C_YELLOW, FONT_H3)

        # ------------------------------------------------------------------
        # 03_chatgpt: Nose-dive + 2nd-try replay (ZERO frozen screen!)
        # ------------------------------------------------------------------
        elif seg_id == "03_chatgpt":
            half = seg["dur"] * 0.52
            is_try2 = local_t >= half
            sub_t = (local_t - half) if is_try2 else local_t
            crash_f = sim_chatgpt[-1]["birds"]["chatgpt"]["died_frame"] or 34
            # Play cleanly through crash + ~20 particle frames, no dead freeze
            max_i = min(len(sim_chatgpt) - 1, crash_f + 22)
            idx = min(max_i, int(sub_t * 30))
            snap = sim_chatgpt[idx]
            # Trigger SFX cleanly on crash (guard frame 0 of each try)
            emit_sfx(sec, snap, (is_new_seg or sub_t < 0.05), idx, prev_sim_idx, fail_buzz=True)
            prev_sim_idx = idx

            since = idx - crash_f
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (0 <= since < 6 and local_f > 2) else (0, 0)
            flash = max(0.0, 0.38 - since * 0.08) if (0 <= since < 5 and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            badge = "ROUND 1  •  CHATGPT (TRY #2!)" if is_try2 else "ROUND 1  •  CHATGPT (41 PARAMS)"
            draw_pill(draw, badge, 118, (12, 54, 44), COMPETITORS["chatgpt"]["color"], C_WHITE, FONT_H3)
            draw_centered(draw, "Still left EVERY weight at 0.0!" if is_try2 else "Left ALL neural weights at 0.0", 198, FONT_H3, (110, 231, 183))

            if since >= 0:
                draw_pill(draw, "SCORE: 0  —  Never jumped once!", 1438, (69, 18, 24), C_RED, C_WHITE, FONT_H3)
            else:
                draw_pill(draw, "Waiting for ChatGPT to jump...", 1438, C_PANEL, C_BORDER, C_MUTED, FONT_BOLD)

        # ------------------------------------------------------------------
        # 04_gemini: Real math, wrong sign -> instant crash + quick cut
        # ------------------------------------------------------------------
        elif seg_id == "04_gemini":
            crash_f = sim_gemini[-1]["birds"]["gemini"]["died_frame"] or 34
            max_i = min(len(sim_gemini) - 1, crash_f + 22)
            # Play at 0.65x slow-mo so the dive fills the voiceover smoothly, only 1s after crash!
            prog = min(1.0, local_t / max(0.1, seg["dur"] - 0.85))
            idx = min(max_i, int(prog * crash_f) if local_t < seg["dur"] - 0.85 else min(max_i, crash_f + int((local_t - (seg["dur"] - 0.85)) * 28)))
            snap = sim_gemini[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx, fail_buzz=True)
            prev_sim_idx = idx

            since = idx - crash_f
            shake = (random.randint(-7, 7), random.randint(-7, 7)) if (0 <= since < 6 and local_f > 2) else (0, 0)
            flash = max(0.0, 0.38 - since * 0.08) if (0 <= since < 5 and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            draw_pill(draw, "ROUND 2  •  GEMINI (9 PARAMS)", 118, (20, 40, 82), COMPETITORS["gemini"]["color"], C_WHITE, FONT_H3)
            draw_centered(draw, "Did the math... wrong sign = instant crash", 198, FONT_H3, (147, 197, 253))

            if since >= 0:
                draw_pill(draw, "SCORE: 0  —  Instant nosedive!", 1438, (69, 18, 24), C_RED, C_WHITE, FONT_H3)
            else:
                draw_pill(draw, "Gemini wrote real physics weights...", 1438, C_PANEL, COMPETITORS["gemini"]["color"], C_WHITE, FONT_BOLD)

        # ------------------------------------------------------------------
        # 05_claude: Progressive speed-up 1x -> 1.6x -> 2.6x up to 43 pipes!
        # ------------------------------------------------------------------
        elif seg_id == "05_claude":
            total_c = len(sim_claude) - 1
            crash_f = sim_claude[-1]["birds"]["claude"]["died_frame"] or (total_c - 20)
            # Non-linear progressive acceleration: u^1.45 accelerates cleanly after pipe 10!
            u = min(1.0, local_t / max(0.1, seg["dur"] - 0.9))
            if local_t < seg["dur"] - 0.9:
                idx = min(crash_f, int((u ** 1.45) * crash_f))
            else:
                idx = min(total_c, crash_f + int((local_t - (seg["dur"] - 0.9)) * 28))
            snap = sim_claude[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx)
            prev_sim_idx = idx

            cb = snap["birds"]["claude"]
            since = idx - crash_f
            shake = (random.randint(-8, 8), random.randint(-8, 8)) if (0 <= since < 10 and local_f > 2) else (0, 0)
            flash = max(0.0, 0.45 - since * 0.06) if (0 <= since < 8 and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            spd_tag = "2.5x SPEED" if cb["score"] >= 25 else ("1.6x SPEED" if cb["score"] >= 10 else "1.0x SPEED")
            draw_pill(draw, f"ROUND 3  •  CLAUDE (21 PARAMS)  •  {spd_tag}", 118, (74, 34, 22), COMPETITORS["claude"]["color"], C_WHITE, FONT_SMALL)
            draw_centered(draw, f"Speed: {snap['speed']:.1f} px/f   •   Pipe Gap: {int(snap['gap'])} px", 198, FONT_BOLD, C_YELLOW)
            draw_centered(draw, str(cb["score"]), GY + 18, FONT_SCORE, C_WHITE)

            if since >= 0:
                draw_pill(draw, "CLAUDE SCORED 43 PIPES  (0 TRAINING!)", 1438, (74, 34, 22), C_YELLOW, C_WHITE, FONT_H3)
            else:
                draw_pill(draw, f"LIVE SCORE: {cb['score']}   •   ZERO TRAINING", 1438, C_PANEL, COMPETITORS["claude"]["color"], C_WHITE, FONT_H3)

        # ------------------------------------------------------------------
        # 06_race505 & 07_race404: 5-Way Simultaneous Boss Races!
        # ------------------------------------------------------------------
        elif seg_id in ("06_race505", "07_race404"):
            sim = sim_race505 if seg_id == "06_race505" else sim_race404
            total_r = len(sim) - 1
            u = min(1.0, local_t / max(0.1, seg["dur"] - 0.9))
            idx = min(total_r, int((u ** 1.25) * total_r))
            snap = sim[idx]
            emit_sfx(sec, snap, (is_new_seg or local_f < 2), idx, prev_sim_idx)
            prev_sim_idx = idx

            shake = (random.randint(-6, 6), random.randint(-6, 6)) if (snap["events"]["crash"] and local_f > 2) else (0, 0)
            flash = 0.22 if (snap["events"]["crash"] and local_f > 2) else 0.0
            paste_game(canvas, snap, show_labels=True, shake=shake, flash=flash)

            title = "5-WAY BOSS RACE  •  MAP 505" if seg_id == "06_race505" else "THE REMATCH  •  MAP 404"
            draw_centered(draw, title, 114, FONT_H2, C_YELLOW if seg_id == "07_race404" else C_WHITE)

            # Compact 5-pill live HUD cleanly above game (y=176..250)
            keys = ["claude", "dqn", "ga", "gemini", "chatgpt"]
            pw = 188
            start_x = (VW - (pw * 5 + 10 * 4)) // 2
            for i, k in enumerate(keys):
                b = snap["birds"][k]
                col = COMPETITORS[k]["color"]
                x0 = start_x + i * (pw + 10)
                bg = (24, 30, 40) if b["alive"] else (45, 20, 24)
                bd = col if b["alive"] else (120, 50, 55)
                draw.rounded_rectangle([x0, 178, x0 + pw, 250], radius=12, fill=bg, outline=bd, width=3)
                draw.text((x0 + 12, 184), COMPETITORS[k]["name"], font=FONT_TINY, fill=col if b["alive"] else C_MUTED)
                sc_txt = f"{b['score']}" if b["alive"] else f"OUT ({b['score']})"
                draw.text((x0 + 12, 212), sc_txt, font=FONT_SMALL, fill=C_WHITE if b["alive"] else (248, 113, 113))

            if snap["alive_count"] == 0:
                if seg_id == "06_race505":
                    draw_pill(draw, "MAP 505 WINNER: MY DQN (26 PIPES)!", 1438, (46, 28, 84), COMPETITORS["dqn"]["color"], C_WHITE, FONT_H3)
                else:
                    draw_pill(draw, "MAP 404 WINNER: CLAUDE (43 PIPES)!", 1438, (74, 34, 22), C_YELLOW, C_WHITE, FONT_H3)
            else:
                lead = max(b["score"] for b in snap["birds"].values())
                draw_pill(draw, f"ALIVE: {snap['alive_count']} / 5   •   LEAD: {lead} PIPES", 1438, C_PANEL, C_BORDER, C_WHITE, FONT_H3)

        # ------------------------------------------------------------------
        # 08_outro: Crisp, high-in-safe-zone 10-Map Leaderboard!
        # ------------------------------------------------------------------
        else:
            ease = 1.0 - (1.0 - min(1.0, local_t / 0.9)) ** 3
            draw_centered(draw, "10-MAP BENCHMARK", 145, FONT_H1, C_WHITE)
            draw_centered(draw, "Average pipes cleared on 10 unseen maps", 218, FONT_BOLD, C_MUTED)

            rows = [
                ("1ST", "claude",  "Claude (0-shot • 21 params)",    bench["claude"]["mean"],  bench["claude"]["max"]),
                ("2ND", "dqn",     "My DQN (1,750 ep • 4,866 p.)",   bench["dqn"]["mean"],     bench["dqn"]["max"]),
                ("3RD", "ga",      "My GA (35 gen • 161 params)",    bench["ga"]["mean"],      bench["ga"]["max"]),
                ("4TH", "gemini",  "Gemini (0-shot • 9 params)",     bench["gemini"]["mean"],  bench["gemini"]["max"]),
                ("5TH", "chatgpt", "ChatGPT (0-shot • 41 params)",   bench["chatgpt"]["mean"], bench["chatgpt"]["max"]),
            ]
            y_start = 295
            row_h = 188
            for idx_r, (rank, key, title, mean_v, max_v) in enumerate(rows):
                y = y_start + idx_r * row_h
                col = COMPETITORS[key]["color"]
                draw.rounded_rectangle([70, y, VW - 110, y + 162], radius=20, fill=C_PANEL, outline=col if idx_r < 3 else C_BORDER, width=3)
                draw.text((98, y + 20), rank, font=FONT_H3, fill=C_YELLOW if idx_r == 0 else C_MUTED)
                draw.text((192, y + 22), title, font=FONT_BOLD, fill=C_WHITE)

                bx0, bx1 = 98, VW - 285
                by0, by1 = y + 90, y + 130
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=(15, 20, 28))
                bw = int((bx1 - bx0) * min(1.0, mean_v / 22.0) * ease)
                if bw > 10:
                    draw.rounded_rectangle([bx0, by0, bx0 + bw, by1], radius=12, fill=col)

                draw.text((VW - 260, y + 76), f"{mean_v * ease:.1f}", font=FONT_H2, fill=C_WHITE)
                draw.text((VW - 260, y + 124), f"max {max_v}", font=FONT_TINY, fill=C_MUTED)

            # CTA strictly inside TikTok safe zone (y = 1265..1430, well above y=1536!)
            draw_pill(draw, "Try to beat them: virgilebausset.github.io", 1275, (30, 41, 59), C_YELLOW, C_WHITE, FONT_H3)
            draw_centered(draw, "LINK IN BIO  •  Pause to check full stats!", 1368, FONT_BOLD, C_YELLOW)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    print("Video stream done. Mixing voiceover + SFX + beat...")
    build_audio(timeline, sfx_events, total_sec)
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-i", str(OUT_DIR / "_v2_video_only.mp4"),
        "-i", str(OUT_WAV),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (OUT_DIR / "_v2_video_only.mp4").unlink(missing_ok=True)
    OUT_WAV.unlink(missing_ok=True)
    print(f"DONE V2! {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MB, {total_sec:.2f}s)")


if __name__ == "__main__":
    main()
