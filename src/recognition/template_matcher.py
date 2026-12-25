from typing import Literal

import numpy as np

from src.segmentation.normalization import normalize_character, normalize_character_soft
from .templates import PLATE_ALPHABET, PLATE_DIGITS, PLATE_LETTERS

SimilarityMetric = Literal["zncc", "iou", "dice", "combined"]


class CharPrediction:
    def __init__(self, char, score, second_best_char, second_best_score, bbox, normalized_mask):
        self.char = char
        self.score = score
        self.second_best_char = second_best_char
        self.second_best_score = second_best_score
        self.bbox = bbox
        self.normalized_mask = normalized_mask


def allowed_chars_for_position(index, zone, main_count):
    if zone == "region":
        return PLATE_DIGITS

    if main_count == 6:
        if index == 0 or index == 4 or index == 5:
            return PLATE_LETTERS
        if index == 1 or index == 2 or index == 3:
            return PLATE_DIGITS

    return PLATE_ALPHABET


def _compute_zncc(image, template):
    img_centered = image - float(np.mean(image))
    tmpl_centered = template - float(np.mean(template))

    img_norm = float(np.sqrt(np.sum(img_centered * img_centered)))
    tmpl_norm = float(np.sqrt(np.sum(tmpl_centered * tmpl_centered)))
    denom = img_norm * tmpl_norm

    if denom < 1e-8:
        return -1.0

    correlation = float(np.sum(img_centered * tmpl_centered)) / denom
    return correlation


def _compute_iou(binary_a, binary_b):
    mask_a = binary_a > 0
    mask_b = binary_b > 0

    intersection = float(np.sum(mask_a & mask_b))
    union = float(np.sum(mask_a | mask_b))
    if union == 0.0:
        return 0.0
    return intersection / union


def _compute_dice(binary_a, binary_b):
    mask_a = binary_a > 0
    mask_b = binary_b > 0

    intersection = float(np.sum(mask_a & mask_b))
    total = float(np.sum(mask_a)) + float(np.sum(mask_b))
    if total == 0.0:
        return 0.0
    return (2.0 * intersection) / total


class TemplateMatcher:
    def __init__(
        self,
        bank,
        metric="combined",
        use_multi_prototype=True,
        use_syntax_constraints=True,
        aspect_weight=0.08,
    ):
        self.bank = bank
        self.metric = metric
        self.use_multi_prototype = use_multi_prototype
        self.use_syntax_constraints = use_syntax_constraints
        self.aspect_weight = aspect_weight

    def _best_zncc_for_char(self, ch, soft_image):
        if self.use_multi_prototype:
            templates = self.bank.prototypes[ch]
        else:
            templates = [self.bank.mean_templates[ch]]

        best_corr = -1.0
        for template in templates:
            corr = _compute_zncc(soft_image, template)
            if corr > best_corr:
                best_corr = corr
        return best_corr

    def _score_class(self, ch, soft_image, binary_image, char_aspect):
        if self.metric == "zncc":
            return self._best_zncc_for_char(ch, soft_image)

        template_binary = self.bank.binary_templates[ch]
        if self.metric == "iou":
            return _compute_iou(binary_image, template_binary)
        if self.metric == "dice":
            return _compute_dice(binary_image, template_binary)

        zncc_score = self._best_zncc_for_char(ch, soft_image)
        dice_score = _compute_dice(binary_image, template_binary)

        expected_aspect = self.bank.aspect_ratios.get(ch, 0.65)
        aspect_diff = abs(char_aspect - expected_aspect)
        if aspect_diff > 0.8:
            aspect_diff = 0.8
        aspect_penalty = self.aspect_weight * aspect_diff

        return 0.78 * zncc_score + 0.22 * dice_score - aspect_penalty

    def classify_char(self, seg_char, candidates=PLATE_ALPHABET):
        norm_bin = normalize_character(seg_char.mask, target_size=self.bank.char_size)
        norm_soft = normalize_character_soft(seg_char.mask, target_size=self.bank.char_size)

        best_char = ""
        best_score = -1e9
        second_char = ""
        second_score = -1e9

        for ch in candidates:
            if ch not in self.bank.prototypes:
                continue

            score = self._score_class(ch, norm_soft, norm_bin, seg_char.aspect_ratio)
            if score > best_score:
                second_score = best_score
                second_char = best_char
                best_score = score
                best_char = ch
            elif score > second_score:
                second_score = score
                second_char = ch

        if second_char == "":
            second_score = -1.0

        return CharPrediction(
            char=best_char,
            score=float(best_score),
            second_best_char=second_char,
            second_best_score=float(second_score),
            bbox=seg_char.bbox,
            normalized_mask=norm_bin,
        )

    def recognize_chars(self, seg_chars):
        main_count = 0
        for item in seg_chars:
            if item.zone == "main":
                main_count += 1

        predictions = []
        main_idx = 0

        for seg_char in seg_chars:
            if self.use_syntax_constraints:
                candidates = allowed_chars_for_position(main_idx, seg_char.zone, main_count)
            else:
                candidates = PLATE_ALPHABET

            if seg_char.zone == "main":
                main_idx += 1

            pred = self.classify_char(seg_char, candidates=candidates)
            predictions.append(pred)

        return predictions
