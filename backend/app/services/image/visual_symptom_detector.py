"""
AgriSarthi AI — Visual Symptom Detector v2
Analyzes raw image pixels to determine problem_type BEFORE CNN.
Key fix: proper distinction between fungal spots vs insect holes using region size + context.

Decision rules (all dynamic, no hardcoded disease names):
  FUNGAL:    brown/dark patches + medium-large blobs + no insect body visible
  INSECT:    small circular holes + very isolated tiny regions + low dark ratio
  BACTERIAL: water-soaked dark + soft edges + spreading
  VIRAL:     yellowing + leaf distortion
"""
from __future__ import annotations
import io
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


class VisualSymptomDetector:

    def analyze(self, image_bytes: bytes) -> dict:
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            arr = np.array(img, dtype=np.float32)
            return self._analyze_array(arr)
        except Exception as e:
            logger.warning(f"Visual symptom detection failed: {e}")
            return self._null_signal()

    def _analyze_array(self, arr: np.ndarray) -> dict:
        h, w, _ = arr.shape
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
        total_pixels = h * w
        notes = []

        # ── COLOR RATIOS ─────────────────────────────────────────────
        # Brown/dark necrotic tissue (leaf spots, blight)
        brown_mask = (r > 60) & (r < 200) & (g < 130) & (b < 110) & (r > g) & (r > b)
        black_mask = (r < 55) & (g < 55) & (b < 55)
        dark_lesion_ratio = float((brown_mask | black_mask).sum()) / total_pixels

        # Very dark (near-black) — could be holes OR severe necrosis
        very_dark_mask = (r < 40) & (g < 40) & (b < 40)
        very_dark_ratio = float(very_dark_mask.sum()) / total_pixels

        # Yellow pixels
        yellow_mask = (r > 150) & (g > 120) & (b < 100) & (r > b) & (g > b)
        yellow_ratio = float(yellow_mask.sum()) / total_pixels

        # White/gray powdery
        white_mask = (r > 180) & (g > 180) & (b > 180) & (np.abs(r.astype(int) - g.astype(int)) < 30)
        white_ratio = float(white_mask.sum()) / total_pixels

        # Orange/rust
        orange_mask = (r > 160) & (g > 70) & (g < 150) & (b < 80)
        orange_ratio = float(orange_mask.sum()) / total_pixels

        # Water-soaked (dark + desaturated)
        sat = np.max(arr, axis=2) - np.min(arr, axis=2)
        wet_dark_mask = (r < 90) & (g < 90) & (b < 90) & (sat < 40)
        wet_dark_ratio = float(wet_dark_mask.sum()) / total_pixels

        # Healthy green
        healthy_green_mask = (g > r) & (g > b) & (g > 80)
        healthy_ratio = float(healthy_green_mask.sum()) / total_pixels
        affected_area_estimate = int(max(0, min(100, (1.0 - healthy_ratio) * 100)))

        # ── TEXTURE ──────────────────────────────────────────────────
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        diff_h = np.diff(gray, axis=0)
        diff_v = np.diff(gray, axis=1)
        edge_variance = float(np.var(diff_h) + np.var(diff_v))
        texture_type = "discrete_spots" if edge_variance > 300 else "soft_spreading"

        # ── REGION ANALYSIS — KEY FIX ─────────────────────────────────
        # Distinguish fungal spots (medium blobs) from insect holes (tiny isolated dots)
        try:
            from scipy.ndimage import label as scipy_label
            dark_binary = ((brown_mask | black_mask) & ~healthy_green_mask).astype(np.uint8)
            labeled, num_features = scipy_label(dark_binary)
            region_sizes = np.bincount(labeled.ravel())[1:] if num_features > 0 else np.array([])

            # Insect holes: very tiny isolated dark regions (< 30 pixels)
            # Fungal spots: medium regions (30-500 pixels) — leaf spot rings, necrotic patches
            # Blight/rot: large spreading regions (> 500 pixels)
            tiny_regions = int((region_sizes < 30).sum()) if len(region_sizes) > 0 else 0
            medium_regions = int(((region_sizes >= 30) & (region_sizes < 500)).sum()) if len(region_sizes) > 0 else 0
            large_regions = int((region_sizes >= 500).sum()) if len(region_sizes) > 0 else 0

            # CRITICAL RULE: if dark_lesion_ratio is high AND medium/large regions dominate
            # → this is FUNGAL disease, NOT insect holes
            # Insect holes are tiny AND the surrounding tissue is still healthy-ish
            insect_hole_indicator = (
                tiny_regions > 15
                and dark_lesion_ratio < 0.08      # low overall dark area
                and medium_regions < tiny_regions  # tiny outnumber medium
                and healthy_ratio > 0.40           # mostly healthy tissue around holes
            )

            fungal_spot_indicator = (
                medium_regions > 3                 # multiple medium-sized spots
                and dark_lesion_ratio > 0.04       # significant dark area
            )

            blight_indicator = large_regions > 2 and dark_lesion_ratio > 0.10

        except Exception:
            tiny_regions = medium_regions = large_regions = 0
            insect_hole_indicator = False
            fungal_spot_indicator = dark_lesion_ratio > 0.04
            blight_indicator = dark_lesion_ratio > 0.10

        # ── SCORING ──────────────────────────────────────────────────
        scores = {"fungal": 0.0, "insect": 0.0, "bacterial": 0.0, "viral": 0.0}
        lesion_type = "none"
        color_signature = "normal"

        # ── FUNGAL SIGNALS ────────────────────────────────────────────
        if dark_lesion_ratio > 0.04:
            scores["fungal"] += dark_lesion_ratio * 4
            color_signature = "brown_black"
            lesion_type = "dry_spots"
            notes.append(f"Dark necrotic area {dark_lesion_ratio*100:.1f}% — fungal lesion signal")

        if fungal_spot_indicator:
            scores["fungal"] += 3.0
            notes.append(f"Multiple medium necrotic spots ({medium_regions}) — leaf spot / blight pattern")
            lesion_type = "dry_spots"

        if blight_indicator:
            scores["fungal"] += 2.5
            scores["bacterial"] += 1.0
            lesion_type = "wet_rot" if texture_type == "soft_spreading" else "dry_spots"
            notes.append(f"Large spreading lesions ({large_regions}) — blight / rot pattern")

        if wet_dark_ratio > 0.06:
            scores["fungal"] += wet_dark_ratio * 5
            scores["bacterial"] += wet_dark_ratio * 2
            lesion_type = "wet_rot"
            notes.append(f"Water-soaked patches {wet_dark_ratio*100:.1f}% — late blight / soft rot")

        if texture_type == "soft_spreading" and dark_lesion_ratio > 0.04:
            scores["fungal"] += 1.5
            scores["bacterial"] += 0.5
            notes.append("Soft-edged spreading — wet rot / late blight")
            lesion_type = "wet_rot"

        if texture_type == "discrete_spots" and dark_lesion_ratio > 0.03:
            scores["fungal"] += 1.0
            notes.append("Sharp-edged spots — early blight / cercospora")

        if white_ratio > 0.07:
            scores["fungal"] += white_ratio * 4
            lesion_type = "mold"
            color_signature = "white_powder"
            notes.append(f"White/gray {white_ratio*100:.1f}% — powdery mildew / mold")

        if orange_ratio > 0.04:
            scores["fungal"] += orange_ratio * 3
            color_signature = "orange_rust"
            lesion_type = "dry_spots"
            notes.append(f"Orange/rust {orange_ratio*100:.1f}% — rust disease")

        # ── INSECT SIGNALS — STRICT GUARD ────────────────────────────
        # Only score insect if the very specific insect_hole_indicator is true
        # This prevents fungal spots from being misclassified as insect holes
        if insect_hole_indicator:
            scores["insect"] += min(tiny_regions / 8, 3.0)
            lesion_type = "holes"
            notes.append(
                f"Small isolated holes ({tiny_regions} tiny regions, healthy tissue {healthy_ratio*100:.0f}%) "
                f"— insect feeding / borer pattern"
            )
        elif tiny_regions > 15 and not insect_hole_indicator:
            # Many tiny regions BUT context says fungal — log this for debugging
            notes.append(
                f"Note: {tiny_regions} tiny dark regions detected but context indicates fungal "
                f"(dark_ratio={dark_lesion_ratio:.2f}, medium={medium_regions}, healthy={healthy_ratio:.2f})"
            )

        # ── VIRAL SIGNALS ─────────────────────────────────────────────
        if yellow_ratio > 0.12:
            scores["viral"] += yellow_ratio * 3
            scores["fungal"] += yellow_ratio * 0.5
            if lesion_type == "none":
                lesion_type = "yellowing"
            color_signature = "yellow_green"
            notes.append(f"Yellowing {yellow_ratio*100:.1f}% — viral / nutrient")

        # ── NORMALIZE ─────────────────────────────────────────────────
        total = sum(scores.values()) or 1.0
        norm = {k: v / total for k, v in scores.items()}
        top_type = max(norm, key=norm.__getitem__)
        top_score = norm[top_type]
        second_score = sorted(norm.values(), reverse=True)[1] if len(norm) > 1 else 0
        confidence = round(min(0.92, top_score * (1.0 + max(0, top_score - second_score))), 3)

        logger.info(
            f"Visual detector v2: type={top_type} conf={confidence:.2f} "
            f"lesion={lesion_type} dark={dark_lesion_ratio:.2f} "
            f"regions(tiny={tiny_regions},med={medium_regions},large={large_regions}) "
            f"insect_indicator={insect_hole_indicator}"
        )

        return {
            "problem_type_hint": top_type,
            "confidence": confidence,
            "lesion_type": lesion_type,
            "color_signature": color_signature,
            "affected_area_estimate": affected_area_estimate,
            "score_breakdown": {k: round(v, 3) for k, v in norm.items()},
            "symptom_notes": notes[:3],
            "raw_symptoms": [lesion_type, color_signature],
        }

    def _null_signal(self) -> dict:
        return {
            "problem_type_hint": None,
            "confidence": 0.0,
            "lesion_type": "none",
            "color_signature": "normal",
            "affected_area_estimate": 0,
            "score_breakdown": {},
            "symptom_notes": ["Visual analysis unavailable"],
            "raw_symptoms": [],
        }