from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.preprocessing.binarization import apply_binarization
from src.preprocessing.illumination import apply_illumination_correction
from src.preprocessing.image_ops import load_image_rgb, to_grayscale
from src.segmentation.normalization import (
    DEFAULT_CHAR_SIZE,
    normalize_character,
    normalize_character_soft,
)
from src.segmentation.plate_segmentation import (
    CANONICAL_PLATE_SIZE,
    resize_plate_canonical,
    segment_plate_characters,
)
from .kmeans import kmeans_numpy

PLATE_DIGITS = tuple("0123456789")
PLATE_LETTERS = tuple("ABCEHKMOPTXY")
PLATE_ALPHABET = PLATE_DIGITS + PLATE_LETTERS


class TemplateBank:
    def __init__(
        self,
        char_size,
        mean_templates,
        binary_templates,
        prototypes,
        aspect_ratios,
        sample_counts,
    ):
        self.char_size = char_size
        self.mean_templates = mean_templates
        self.binary_templates = binary_templates
        self.prototypes = prototypes
        self.aspect_ratios = aspect_ratios
        self.sample_counts = sample_counts

    def save(self, path):
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "char_size": np.array(self.char_size, dtype=np.int32),
            "alphabet": np.array(sorted(self.mean_templates.keys())),
        }

        for ch, tmpl in self.mean_templates.items():
            payload[f"mean_{ch}"] = tmpl.astype(np.float32)
            payload[f"bin_{ch}"] = self.binary_templates[ch].astype(np.uint8)
            payload[f"proto_{ch}"] = self.prototypes[ch].astype(np.float32)
            payload[f"aspect_{ch}"] = np.array([self.aspect_ratios[ch]], dtype=np.float32)
            payload[f"count_{ch}"] = np.array([self.sample_counts[ch]], dtype=np.int32)

        np.savez_compressed(file_path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(str(path), allow_pickle=False) as data:
            char_size = (int(data["char_size"][0]), int(data["char_size"][1]))
            alphabet = []
            for ch in data["alphabet"]:
                alphabet.append(str(ch))

            mean_templates = {}
            binary_templates = {}
            prototypes = {}
            aspect_ratios = {}
            sample_counts = {}

            for ch in alphabet:
                mean_templates[ch] = data[f"mean_{ch}"].astype(np.float32)
                binary_templates[ch] = data[f"bin_{ch}"].astype(np.uint8)
                prototypes[ch] = data[f"proto_{ch}"].astype(np.float32)
                aspect_ratios[ch] = float(data[f"aspect_{ch}"][0])
                sample_counts[ch] = int(data[f"count_{ch}"][0])

        return cls(
            char_size=char_size,
            mean_templates=mean_templates,
            binary_templates=binary_templates,
            prototypes=prototypes,
            aspect_ratios=aspect_ratios,
            sample_counts=sample_counts,
        )


def _load_sans_font(font_size=58):
    candidates = [
        "arialbd.ttf",
        "arial.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_synthetic_template_bank(char_size=DEFAULT_CHAR_SIZE):
    font = _load_sans_font(58)
    mean_templates = {}
    binary_templates = {}
    prototypes = {}
    aspect_ratios = {}
    sample_counts = {}

    for ch in PLATE_ALPHABET:
        img = Image.new("L", (80, 80), 0)
        draw = ImageDraw.Draw(img)
        draw.text((14, 10), ch, fill=255, font=font)
        canvas = np.asarray(img, dtype=np.uint8)

        mask = np.zeros(canvas.shape, dtype=np.uint8)
        mask[canvas >= 127] = 255

        ys, xs = np.nonzero(mask > 0)
        if xs.size > 0:
            glyph_w = int(np.max(xs)) - int(np.min(xs)) + 1
            glyph_h = int(np.max(ys)) - int(np.min(ys)) + 1
            aspect = float(glyph_w / max(glyph_h, 1))
        else:
            aspect = 0.7

        norm_bin = normalize_character(mask, target_size=char_size)
        norm_soft = normalize_character_soft(mask, target_size=char_size)

        mean_templates[ch] = norm_soft
        binary_templates[ch] = norm_bin
        prototypes[ch] = np.array([norm_soft], dtype=np.float32)
        aspect_ratios[ch] = aspect
        sample_counts[ch] = 1

    return TemplateBank(
        char_size=char_size,
        mean_templates=mean_templates,
        binary_templates=binary_templates,
        prototypes=prototypes,
        aspect_ratios=aspect_ratios,
        sample_counts=sample_counts,
    )


def build_template_bank_from_plates(
    labeled_paths,
    char_size=DEFAULT_CHAR_SIZE,
    n_prototypes=5,
    illumination_method="clahe",
    binarization_method="sauvola",
    max_samples_per_class=800,
):
    collected_soft = {}
    collected_aspect = {}
    for ch in PLATE_ALPHABET:
        collected_soft[ch] = []
        collected_aspect[ch] = []

    stats = {"total_plates": 0, "aligned_plates": 0, "extracted_chars": 0}

    for img_path, label in labeled_paths:
        stats["total_plates"] += 1
        try:
            rgb = load_image_rgb(img_path)
        except (OSError, ValueError):
            continue

        gray = to_grayscale(rgb, channel_order="rgb")
        gray = resize_plate_canonical(gray, CANONICAL_PLATE_SIZE)
        corr = apply_illumination_correction(gray, method=illumination_method)
        binary = apply_binarization(corr, method=binarization_method, invert=True)
        seg = segment_plate_characters(binary)

        if len(seg.chars) != len(label):
            continue

        main_cnt = 0
        for char in seg.chars:
            if char.zone == "main":
                main_cnt += 1
        reg_cnt = len(seg.chars) - main_cnt

        if main_cnt != 6 or reg_cnt != (len(label) - 6):
            continue

        stats["aligned_plates"] += 1
        for i in range(len(label)):
            seg_char = seg.chars[i]
            ch = label[i]
            if ch not in collected_soft:
                continue
            if len(collected_soft[ch]) >= max_samples_per_class:
                continue

            soft = normalize_character_soft(seg_char.mask, target_size=char_size)
            collected_soft[ch].append(soft)
            collected_aspect[ch].append(seg_char.aspect_ratio)
            stats["extracted_chars"] += 1

    fallback = build_synthetic_template_bank(char_size=char_size)
    mean_templates = {}
    binary_templates = {}
    prototypes = {}
    aspect_ratios = {}
    sample_counts = {}

    target_h = char_size[1]
    target_w = char_size[0]

    for ch in PLATE_ALPHABET:
        samples = collected_soft[ch]
        sample_counts[ch] = len(samples)

        if len(samples) == 0:
            mean_templates[ch] = fallback.mean_templates[ch]
            binary_templates[ch] = fallback.binary_templates[ch]
            prototypes[ch] = fallback.prototypes[ch]
            aspect_ratios[ch] = fallback.aspect_ratios[ch]
            continue

        stack = np.array(samples, dtype=np.float32)
        init_mean = np.mean(stack, axis=0)
        mean_norm = float(np.linalg.norm(init_mean)) + 1e-8

        similarities = []
        for sample in samples:
            dot = float(np.sum(sample * init_mean))
            sample_norm = float(np.linalg.norm(sample)) + 1e-8
            similarities.append(dot / (sample_norm * mean_norm))

        if len(samples) >= 20:
            threshold = float(np.percentile(similarities, 15))
            kept_samples = []
            kept_aspects = []
            for i in range(len(samples)):
                if similarities[i] >= threshold:
                    kept_samples.append(samples[i])
                    kept_aspects.append(collected_aspect[ch][i])
            stack = np.array(kept_samples, dtype=np.float32)
        else:
            kept_aspects = collected_aspect[ch]

        mean_tmpl = np.mean(stack, axis=0).astype(np.float32)
        mean_templates[ch] = mean_tmpl

        bin_tmpl = np.zeros(mean_tmpl.shape, dtype=np.uint8)
        bin_tmpl[mean_tmpl >= 0.45] = 255
        binary_templates[ch] = bin_tmpl
        aspect_ratios[ch] = float(np.median(kept_aspects))

        k_clusters = min(n_prototypes, max(1, len(stack) // 12))
        if k_clusters <= 1:
            prototypes[ch] = np.array([mean_tmpl], dtype=np.float32)
        else:
            flat_data = stack.reshape(len(stack), -1)
            centers, _, _ = kmeans_numpy(
                flat_data,
                n_clusters=k_clusters,
                max_iter=35,
                n_init=3,
                seed=42,
            )
            centers_2d = centers.reshape(k_clusters, target_h, target_w).astype(np.float32)
            all_protos = [mean_tmpl]
            for ci in range(k_clusters):
                all_protos.append(centers_2d[ci])
            prototypes[ch] = np.array(all_protos, dtype=np.float32)

    bank = TemplateBank(
        char_size=char_size,
        mean_templates=mean_templates,
        binary_templates=binary_templates,
        prototypes=prototypes,
        aspect_ratios=aspect_ratios,
        sample_counts=sample_counts,
    )
    return bank, stats
