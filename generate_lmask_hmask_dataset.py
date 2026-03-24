# generate_lmask_hmask_dataset.py
"""
Synthetic dataset generator for AI Shovel fine-tuning:
- Task: determine whether an incoming horizontal arrow points to LMASK/HMASK or not.
- Output: train + eval JSONL with base64-encoded PNGs and ground-truth labels.
- Balanced class distribution controlled by probability parameters.

Usage (CLI):
    python generate_lmask_hmask_dataset.py \
        --out_train train_data.jsonl \
        --out_eval eval_dataset.jsonl \
        --n 12000 --eval_ratio 0.1 \
        --p_lmask 0.25 --p_hmask 0.25 --p_both 0.25 --p_neither 0.25 \
        --hard_negative_prob 0.35 \
        --rare_mask_prob 0.08 \
        --seed 123
"""

from __future__ import annotations
import base64
import io
import json
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

from PIL import Image, ImageDraw, ImageFont, ImageFilter

# -------------------------------
# Config dataclass
# -------------------------------

@dataclass
class GenConfig:
    width: int = 640
    height: int = 420
    margin: int = 24
    block_width: int = 240
    block_rows: int = 12
    num_arrows_range: Tuple[int, int] = (1, 4)
    font_paths: Tuple[str, ...] = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    base_font_size: Tuple[int, int] = (12, 16)
    line_thickness_range: Tuple[int, int] = (2, 4)
    arrow_head_len: Tuple[int, int] = (10, 16)
    arrow_head_angle_deg: Tuple[float, float] = (20.0, 40.0)
    dotted_prob: float = 0.25
    blur_prob: float = 0.25
    blur_radius: Tuple[float, float] = (0.3, 0.8)
    jpeg_artifact_prob: float = 0.35
    jpeg_quality_range: Tuple[int, int] = (65, 90)
    noise_line_prob: float = 0.25
    noise_line_count: Tuple[int, int] = (1, 3)

DISTRACTOR_LABELS = [
    "IN", "PV", "HA", "HHA", "LA", "LLA", "FILT", "FAULT", "PV1", "PV2",
    "ALM", "OK", "RUN", "EN", "RST", "STAT", "TMP", "ANA", "DIG"
]

# -------------------------------
# Utility functions
# -------------------------------

def try_load_font(paths: Tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_horizontal_arrow(draw: ImageDraw.ImageDraw, start_x: int, end_x: int, y: int,
                          thickness: int, dotted: bool, head_len: int, head_angle_deg: float,
                          color=(0, 0, 0)):
    """Draw a horizontal arrow from (start_x, y) to (end_x, y)."""
    if dotted:
        total_len = abs(end_x - start_x)
        seg_len = 6
        gap_len = 6
        n = int(total_len // (seg_len + gap_len)) + 1
        for i in range(n):
            t0 = i * (seg_len + gap_len) / total_len
            t1 = min((i * (seg_len + gap_len) + seg_len) / total_len, 1.0)
            x0 = int(start_x + (end_x - start_x) * t0)
            x1 = int(start_x + (end_x - start_x) * t1)
            draw.line([(x0, y), (x1, y)], fill=color, width=thickness)
    else:
        draw.line([(start_x, y), (end_x, y)], fill=color, width=thickness)

    # Arrow head
    angle = 0.0 if end_x > start_x else math.pi
    a1 = angle + math.radians(180 - head_angle_deg)
    a2 = angle - math.radians(180 - head_angle_deg)
    hx1 = int(end_x + head_len * math.cos(a1))
    hy1 = int(y + head_len * math.sin(a1))
    hx2 = int(end_x + head_len * math.cos(a2))
    hy2 = int(y + head_len * math.sin(a2))
    draw.line([(end_x, y), (hx1, hy1)], fill=color, width=thickness)
    draw.line([(end_x, y), (hx2, hy2)], fill=color, width=thickness)


def add_noise_lines(img: Image.Image, cfg: GenConfig, rng: random.Random):
    if rng.random() > cfg.noise_line_prob:
        return img
    draw = ImageDraw.Draw(img)
    count = rng.randint(*cfg.noise_line_count)
    for _ in range(count):
        x0 = rng.randint(0, img.width)
        y0 = rng.randint(0, img.height)
        x1 = min(max(0, x0 + rng.randint(-60, 60)), img.width)
        y1 = min(max(0, y0 + rng.randint(-60, 60)), img.height)
        draw.line([(x0, y0), (x1, y1)], fill=(0, 0, 0, 80), width=rng.randint(1, 2))
    return img


def maybe_apply_artifacts(img: Image.Image, cfg: GenConfig, rng: random.Random) -> Image.Image:
    if rng.random() < cfg.blur_prob:
        r = rng.uniform(*cfg.blur_radius)
        img = img.filter(ImageFilter.GaussianBlur(r))
    if rng.random() < cfg.jpeg_artifact_prob:
        q = rng.randint(*cfg.jpeg_quality_range)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img

# -------------------------------
# Diagram generation
# -------------------------------

def _pick_target_class(rng: random.Random, p_lmask: float, p_hmask: float,
                       p_both: float, p_neither: float) -> str:
    """Pick target class based on probabilities."""
    r = rng.random()
    if r < p_lmask:
        return "lmask_only"
    elif r < p_lmask + p_hmask:
        return "hmask_only"
    elif r < p_lmask + p_hmask + p_both:
        return "both"
    else:
        return "neither"


def _get_adjacent_rows(row: int, num_rows: int) -> List[int]:
    """Return rows adjacent to the given row."""
    adj = []
    if row > 0:
        adj.append(row - 1)
    if row < num_rows - 1:
        adj.append(row + 1)
    return adj


def generate_sample(cfg: GenConfig,
                    target_class: str,
                    hard_negative_prob: float,
                    rare_mask_prob: float,
                    rng: random.Random) -> Tuple[Image.Image, Dict]:
    """
    Create a single synthetic sample with controlled arrow targeting.
    target_class: "lmask_only", "hmask_only", "both", or "neither"
    """
    W, H = cfg.width, cfg.height
    img = Image.new("RGB", (W, H), color="white")
    draw = ImageDraw.Draw(img)

    font_size = rng.randint(*cfg.base_font_size)
    font = try_load_font(cfg.font_paths, font_size)

    block_w = cfg.block_width + rng.randint(-10, 20)
    block_h = H - 2 * cfg.margin - rng.randint(0, 40)
    block_x1 = W - cfg.margin - block_w
    block_y1 = cfg.margin + rng.randint(-10, 10)
    block_x2 = block_x1 + block_w
    block_y2 = block_y1 + block_h

    thickness = rng.randint(*cfg.line_thickness_range)
    draw.rectangle([block_x1, block_y1, block_x2, block_y2], outline=(0, 0, 0), width=thickness)

    rows = cfg.block_rows
    row_h = block_h // rows

    # Place LMASK and HMASK in random rows
    l_row = rng.randrange(rows)
    h_row = rng.randrange(rows)
    while h_row == l_row:
        h_row = rng.randrange(rows)

    labels_by_row: List[str] = [""] * rows

    use_llmask = rng.random() < rare_mask_prob
    use_hhmask = rng.random() < rare_mask_prob
    labels_by_row[l_row] = "LLMASK" if use_llmask else "LMASK"
    labels_by_row[h_row] = "HHMASK" if use_hhmask else "HMASK"

    # Fill remaining rows with distractors
    available_distractors = DISTRACTOR_LABELS.copy()
    rng.shuffle(available_distractors)
    di = 0
    for r in range(rows):
        if labels_by_row[r]:
            continue
        labels_by_row[r] = available_distractors[di % len(available_distractors)]
        di += 1

    # Draw row lines and labels
    for r in range(rows):
        y = block_y1 + r * row_h
        draw.line([(block_x1, y), (block_x2, y)], fill=(0, 0, 0), width=1)
        tx = block_x1 + 8
        ty = y + row_h // 2 - font_size // 2
        draw.text((tx, ty), labels_by_row[r], fill=(0, 0, 0), font=font)
    draw.line([(block_x1, block_y2), (block_x2, block_y2)], fill=(0, 0, 0), width=1)

    def row_center_y(r: int) -> int:
        return block_y1 + r * row_h + row_h // 2

    # Determine which rows arrows must/must-not hit
    mask_rows = {l_row, h_row}
    distractor_rows = [r for r in range(rows) if r not in mask_rows]

    # Build required target rows based on target_class
    required_hits = set()
    if target_class == "lmask_only":
        required_hits.add(l_row)
    elif target_class == "hmask_only":
        required_hits.add(h_row)
    elif target_class == "both":
        required_hits.add(l_row)
        required_hits.add(h_row)
    # "neither" — no required mask hits

    # Determine number of arrows
    num_arrows = rng.randint(*cfg.num_arrows_range)
    num_arrows = max(num_arrows, len(required_hits))  # ensure enough arrows

    # Build list of target rows for each arrow
    target_rows = list(required_hits)

    # Fill remaining arrows with non-conflicting rows
    forbidden_mask_rows = mask_rows - required_hits  # mask rows we must NOT hit
    for _ in range(num_arrows - len(target_rows)):
        if target_class == "neither" and rng.random() < hard_negative_prob:
            # Hard negative: target row adjacent to LMASK or HMASK
            adj = _get_adjacent_rows(rng.choice([l_row, h_row]), rows)
            adj = [r for r in adj if r not in mask_rows]
            if adj:
                target_rows.append(rng.choice(adj))
                continue
        # Pick a safe distractor row
        safe = [r for r in distractor_rows if r not in forbidden_mask_rows]
        if safe:
            target_rows.append(rng.choice(safe))
        else:
            target_rows.append(rng.choice(distractor_rows))

    rng.shuffle(target_rows)

    # Draw arrows (horizontal)
    hit_rows = []
    for target_row in target_rows:
        dotted = rng.random() < cfg.dotted_prob
        head_len = rng.randint(*cfg.arrow_head_len)
        head_angle = rng.uniform(*cfg.arrow_head_angle_deg)
        start_x = rng.randint(cfg.margin, W // 2)
        end_x = block_x1 - rng.randint(2, 10)

        # Y position: center of target row with small jitter (stay within row)
        y = row_center_y(target_row) + rng.randint(-row_h // 4, row_h // 4)
        y = max(block_y1 + 2, min(block_y2 - 2, y))

        draw_horizontal_arrow(draw, start_x, end_x, y,
                              thickness=rng.randint(*cfg.line_thickness_range),
                              dotted=dotted, head_len=head_len, head_angle_deg=head_angle)

        # Determine actual hit row
        clipped_y = max(block_y1, min(block_y2 - 1, y))
        actual_row = min(rows - 1, max(0, (clipped_y - block_y1) // row_h))
        hit_rows.append(actual_row)

    img = add_noise_lines(img, cfg, rng)
    img = maybe_apply_artifacts(img, cfg, rng)

    # Build label
    hit_labels = [labels_by_row[r] for r in hit_rows]
    label_dict = {
        "LMASK": any(lbl in ("LMASK", "LLMASK") for lbl in hit_labels),
        "HMASK": any(lbl in ("HMASK", "HHMASK") for lbl in hit_labels),
    }

    return img, label_dict


# -------------------------------
# Dataset generation
# -------------------------------

def image_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_dataset(out_train: str,
                     out_eval: str,
                     n_samples: int = 12000,
                     eval_ratio: float = 0.1,
                     p_lmask: float = 0.25,
                     p_hmask: float = 0.25,
                     p_both: float = 0.25,
                     p_neither: float = 0.25,
                     hard_negative_prob: float = 0.35,
                     rare_mask_prob: float = 0.08,
                     seed: Optional[int] = None,
                     cfg: Optional[GenConfig] = None) -> None:
    if cfg is None:
        cfg = GenConfig()
    rng = random.Random(seed)

    n_eval = int(n_samples * eval_ratio)
    n_train = n_samples - n_eval

    # Generate all samples, then split
    all_records = []
    counts = {"lmask_only": 0, "hmask_only": 0, "both": 0, "neither": 0}

    for _ in range(n_samples):
        target_class = _pick_target_class(rng, p_lmask, p_hmask, p_both, p_neither)
        counts[target_class] += 1

        img, label_dict = generate_sample(
            cfg, target_class=target_class,
            hard_negative_prob=hard_negative_prob,
            rare_mask_prob=rare_mask_prob,
            rng=rng,
        )
        b64 = image_to_base64_png(img)
        rec = {
            "image": b64,
            "conversations": [
                {"from": "human", "value": "Analyze masking"},
                {"from": "assistant", "value": label_dict}
            ]
        }
        all_records.append(rec)

    # Shuffle and split
    rng.shuffle(all_records)
    train_records = all_records[:n_train]
    eval_records = all_records[n_train:]

    for path, records in [(out_train, train_records), (out_eval, eval_records)]:
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Print stats
    print(f"Generated {n_samples} samples (train: {n_train}, eval: {n_eval})")
    print(f"Target distribution: {counts}")

    # Verify actual label distribution
    for name, records in [("train", train_records), ("eval", eval_records)]:
        dist = {"FF": 0, "FT": 0, "TF": 0, "TT": 0}
        for rec in records:
            gt = rec["conversations"][1]["value"]
            l, h = gt["LMASK"], gt["HMASK"]
            dist[("T" if l else "F") + ("T" if h else "F")] += 1
        total = len(records)
        print(f"\n{name} actual distribution ({total} samples):")
        for k, v in sorted(dist.items()):
            lm, hm = k[0] == "T", k[1] == "T"
            print(f"  LMASK={lm}, HMASK={hm}: {v}/{total} ({v/total:.1%})")


# -------------------------------
# CLI
# -------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic LMASK/HMASK dataset")
    parser.add_argument("--out_train", type=str, default="train_data.jsonl")
    parser.add_argument("--out_eval", type=str, default="eval_dataset.jsonl")
    parser.add_argument("--n", type=int, default=12000, help="Total samples")
    parser.add_argument("--eval_ratio", type=float, default=0.1, help="Fraction for eval")
    parser.add_argument("--p_lmask", type=float, default=0.25)
    parser.add_argument("--p_hmask", type=float, default=0.25)
    parser.add_argument("--p_both", type=float, default=0.25)
    parser.add_argument("--p_neither", type=float, default=0.25)
    parser.add_argument("--hard_negative_prob", type=float, default=0.35)
    parser.add_argument("--rare_mask_prob", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    generate_dataset(
        out_train=args.out_train,
        out_eval=args.out_eval,
        n_samples=args.n,
        eval_ratio=args.eval_ratio,
        p_lmask=args.p_lmask,
        p_hmask=args.p_hmask,
        p_both=args.p_both,
        p_neither=args.p_neither,
        hard_negative_prob=args.hard_negative_prob,
        rare_mask_prob=args.rare_mask_prob,
        seed=args.seed,
    )
