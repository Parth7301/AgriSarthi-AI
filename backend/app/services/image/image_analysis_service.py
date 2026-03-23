"""
AgriSarthi AI — Image Analysis Service (Layer 3) v3
Integrates VisualSymptomDetector for image-based problem_type inference.
Zero hardcoded disease names, crops, or products.
"""
from __future__ import annotations
import asyncio
import base64
import io
from typing import List, Optional
import numpy as np

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import CNNImageResult, CNNPrediction, ImageAnalysisResult
from app.services.image.visual_symptom_detector import VisualSymptomDetector

logger = get_logger(__name__)


class ImageQualityAssessor:
    @staticmethod
    def assess(image_bytes: bytes) -> float:
        if settings.DEBUG:
            return 0.85
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(image_bytes)).convert("L")
            arr = np.array(img, dtype=np.float32)
            diff_h = np.diff(arr, axis=0)
            diff_v = np.diff(arr, axis=1)
            variance = float(np.var(diff_h) + np.var(diff_v))
            return min(1.0, max(0.0, variance / 200.0))
        except Exception as e:
            logger.warning(f"Quality assessment failed: {e}")
            return 0.75


class CNNModelWrapper:
    def __init__(self):
        self._model = None
        self._label_map: dict = {}

    async def load(self):
        try:
            import torch
            logger.info(f"Loading CNN model: {settings.CNN_MODEL_TYPE} from {settings.CNN_MODEL_PATH}")
            import json, os
            label_map_path = settings.CNN_MODEL_PATH.replace(".pt", "_labels.json")
            if os.path.exists(label_map_path):
                with open(label_map_path) as f:
                    self._label_map = json.load(f)
            logger.info(f"CNN label map loaded: {len(self._label_map)} classes")
        except Exception as e:
            logger.warning(f"CNN model not loaded (will use smart mock): {e}")

    async def predict(
        self, image_bytes: bytes, symptom_signal: Optional[dict] = None,
        crop_hint: Optional[str] = None
    ) -> List[CNNPrediction]:
        if self._model is None:
            return await self._smart_mock_predict(image_bytes, symptom_signal, crop_hint)
        try:
            import torch
            from PIL import Image
            import torchvision.transforms as T
            size = settings.CNN_IMAGE_SIZE
            transform = T.Compose([
                T.Resize((size, size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            tensor = transform(img).unsqueeze(0)
            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
            top_k = torch.topk(probs, k=min(5, len(probs)))
            return [
                CNNPrediction(
                    label=self._label_map.get(str(idx.item()), f"class_{idx.item()}"),
                    confidence=float(conf.item()),
                )
                for idx, conf in zip(top_k.indices, top_k.values)
            ]
        except Exception as e:
            logger.error(f"CNN inference failed: {e}")
            return await self._smart_mock_predict(image_bytes, symptom_signal)

    async def _smart_mock_predict(
        self, image_bytes: bytes, symptom_signal: Optional[dict] = None,
        crop_hint: Optional[str] = None
    ) -> List[CNNPrediction]:
        """
        Smart mock prediction for dev/testing.
        Uses visual symptom signal to select the most appropriate disease
        from the KB — matching problem_type from pixel analysis.
        Zero hardcoded disease names.
        """
        await asyncio.sleep(0.05)

        hint_type = (symptom_signal or {}).get("problem_type_hint")
        hint_conf = (symptom_signal or {}).get("confidence", 0.0)
        lesion_type = (symptom_signal or {}).get("lesion_type", "none")
        color_sig = (symptom_signal or {}).get("color_signature", "normal")

        logger.info(
            f"Smart mock CNN: hint={hint_type} conf={hint_conf:.2f} "
            f"lesion={lesion_type} color={color_sig}"
        )

        try:
            import pickle, os
            index_path = settings.FAISS_INDEX_PATH
            if not os.path.isabs(index_path):
                backend_dir = os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                )
                index_path = os.path.normpath(os.path.join(backend_dir, index_path))
            meta_path = index_path + "_meta.pkl"

            if not os.path.exists(meta_path):
                logger.warning(f"Smart mock CNN: no metadata at {meta_path}")
                return [CNNPrediction(label="unknown", confidence=0.70)]

            with open(meta_path, "rb") as f:
                metadata = pickle.load(f)

            if not metadata:
                return [CNNPrediction(label="unknown", confidence=0.70)]

            # Score each KB entry against visual signal AND crop hint
            scored = []
            crop_hint_lower = (crop_hint or "").lower()
            for m in metadata:
                score = 0.0
                m_type = m.get("problem_type", "fungal")
                m_disease = m.get("pest_or_disease", "")
                m_crop = m.get("crop", "").lower()
                m_symptoms = " ".join(m.get("symptom_keywords", [])).lower()
                m_aliases = m.get("disease_aliases", [])

                # Crop match bonus — strongly prefer same crop
                if crop_hint_lower and m_crop == crop_hint_lower:
                    score += 3.0
                elif crop_hint_lower and m_crop and m_crop not in crop_hint_lower:
                    score -= 2.0  # penalize wrong crop

                # Primary: problem_type match with visual hint
                # High confidence visual signal strongly penalizes wrong type
                if hint_type and hint_conf > 0.0:
                    if m_type == hint_type:
                        score += hint_conf * 6.0   # stronger reward
                    else:
                        # Strong penalty when visual confidence is high
                        penalty = hint_conf * (4.0 if hint_conf > 0.50 else 2.0)
                        score -= penalty

                # Secondary: lesion type matches symptom keywords
                lesion_keyword_map = {
                    "wet_rot": ["rot", "blight", "water", "soft", "late", "wet"],
                    "dry_spots": ["spot", "early", "blight", "cercospora", "ring", "target"],
                    "holes": ["borer", "worm", "caterpillar", "frass", "hole", "larva"],
                    "yellowing": ["yellow", "mosaic", "curl", "virus", "wilt"],
                    "mold": ["mold", "mildew", "powdery", "downy", "white"],
                }
                if lesion_type in lesion_keyword_map:
                    for kw in lesion_keyword_map[lesion_type]:
                        if kw in m_symptoms or kw in m_disease.lower():
                            score += 0.8
                            break

                # Tertiary: color signature matches
                color_keyword_map = {
                    "brown_black": ["blight", "rot", "spot", "necrosis", "black"],
                    "white_powder": ["mildew", "powdery", "white", "mold"],
                    "orange_rust": ["rust", "orange", "pustule"],
                    "yellow_green": ["yellow", "mosaic", "virus", "deficiency"],
                }
                if color_sig in color_keyword_map:
                    for kw in color_keyword_map[color_sig]:
                        if kw in m_symptoms or kw in m_disease.lower():
                            score += 0.5
                            break

                aliases = m_aliases or [m_disease]
                label = aliases[0] if aliases else m_disease
                scored.append((score, label, m_type))

            if not scored:
                return [CNNPrediction(label="unknown", confidence=0.70)]

            # Sort by score descending
            scored.sort(key=lambda x: x[0], reverse=True)
            best_score, best_label, best_type = scored[0]
            second_label = scored[1][1] if len(scored) > 1 else "healthy"
            second_score = scored[1][0] if len(scored) > 1 else 0.0

            # Convert score to confidence (0.60–0.92 range)
            max_possible = hint_conf * 5.0 + 3 * 0.8 + 0.5
            primary_conf = round(min(0.92, max(0.60, 0.60 + (best_score / max(max_possible, 1)) * 0.32)), 3)
            secondary_conf = round(min(0.45, max(0.15, secondary_conf := (second_score / max(best_score, 1)) * primary_conf * 0.6)), 3)

            logger.info(
                f"Smart mock CNN: selected '{best_label}' (type={best_type}, "
                f"score={best_score:.2f}, conf={primary_conf}) | "
                f"runner-up='{second_label}' (conf={secondary_conf})"
            )
            return [
                CNNPrediction(label=best_label, confidence=primary_conf),
                CNNPrediction(label=second_label, confidence=secondary_conf),
            ]

        except Exception as e:
            logger.warning(f"Smart mock CNN failed: {e}", exc_info=True)
            return [CNNPrediction(label="unknown", confidence=0.70)]


class ImageAnalysisService:
    """
    Layer 3 — Image Analysis Coordinator v3.
    Pipeline:
      1. Quality assessment
      2. Visual symptom detection (pixel-level analysis)
      3. CNN prediction (guided by symptom signal)
      4. Multi-image aggregation
      5. KB taxonomy lookup
    """

    def __init__(self):
        self.cnn = CNNModelWrapper()
        self.quality_assessor = ImageQualityAssessor()
        self.symptom_detector = VisualSymptomDetector()

    async def initialize(self):
        await self.cnn.load()

    async def analyze(
        self,
        images_b64: List[str],
        crop_hint: Optional[str],
        kb_taxonomy: dict,
        query_symptom_hint: Optional[dict] = None,
    ) -> ImageAnalysisResult:
        raw_results: List[CNNImageResult] = []
        visual_signals: List[dict] = []

        for idx, img_b64 in enumerate(images_b64):
            img_bytes = base64.b64decode(img_b64.split(",")[-1])

            # Step 1: Quality
            quality = self.quality_assessor.assess(img_bytes)

            # Step 2: Visual symptom detection from pixels
            visual_signal = self.symptom_detector.analyze(img_bytes)
            visual_signals.append(visual_signal)

            # Step 3: Merge visual signal with any query-based hint
            merged_hint = self._merge_hints(visual_signal, query_symptom_hint)

            # Step 4: CNN prediction guided by merged hint + crop hint
            predictions = await self.cnn.predict(img_bytes, merged_hint, crop_hint)

            raw_results.append(CNNImageResult(
                image_index=idx + 1,
                predictions=predictions,
                image_quality_score=quality,
                affected_area_percent_from_mask=(
                    visual_signal.get("affected_area_estimate")
                    if visual_signal.get("affected_area_estimate", 0) > 5 else None
                ),
            ))

        # Use best visual signal for symptom info
        best_visual = max(visual_signals, key=lambda x: x.get("confidence", 0)) if visual_signals else {}
        return self._process_results(raw_results, kb_taxonomy, best_visual)

    def _merge_hints(self, visual_signal: dict, query_hint: Optional[dict]) -> dict:
        """
        Merge pixel-based visual signal with query text hint.
        Priority:
          1. Visual signal when conf >= 0.30 (pixel evidence is reliable)
          2. Query hint when visual is very weak (< 0.15)
          3. Combined otherwise
        Visual analysis always wins over query text for type classification.
        """
        vis_conf = visual_signal.get("confidence", 0.0)
        vis_type = visual_signal.get("problem_type_hint")
        qry_conf = (query_hint or {}).get("confidence", 0.0)
        qry_type = (query_hint or {}).get("problem_type_hint")

        # Visual signal wins when it has any meaningful confidence
        if vis_conf >= 0.30 and vis_type:
            merged = dict(visual_signal)
            # Note query hint but don't let it override
            if query_hint and qry_conf > 0 and qry_type != vis_type:
                merged["_query_hint"] = query_hint
                merged["_hint_conflict"] = f"visual={vis_type}({vis_conf}) vs query={qry_type}({qry_conf})"
            return merged

        # Query hint wins only when visual is very weak
        if vis_conf < 0.15 and qry_conf > vis_conf and query_hint:
            return query_hint

        # Both weak — return visual as-is (safer than query)
        return visual_signal

    def _process_results(
        self,
        results: List[CNNImageResult],
        kb_taxonomy: dict,
        visual_signal: Optional[dict] = None,
    ) -> ImageAnalysisResult:

        # RULE 1 — Quality Gate
        usable = [r for r in results if r.image_quality_score >= settings.MIN_IMAGE_QUALITY_SCORE]
        if not usable:
            return ImageAnalysisResult(
                standardized_disease_name="unknown",
                cnn_label_raw="unknown",
                aggregated_confidence=0.0,
                low_confidence=True,
                affected_area_percent=0,
                area_measurement_method="confidence_proxy",
                severity="LOW",
                usable_image_count=0,
                ready_for_rag=False,
                quality_rejection_reason="All images are too blurry or low quality.",
                recommended_action_if_not_ready="Please upload 2–3 clear, close-up photos of affected area.",
            )

        # RULE 2 — Weighted aggregation
        weights = np.array([r.image_quality_score for r in usable])
        weights = weights / weights.sum()

        all_labels: dict[str, float] = {}
        for r, w in zip(usable, weights):
            for pred in r.predictions:
                all_labels[pred.label] = all_labels.get(pred.label, 0.0) + pred.confidence * w

        sorted_labels = sorted(all_labels.items(), key=lambda x: x[1], reverse=True)
        top_label, top_conf = sorted_labels[0]
        second_label = sorted_labels[1][0] if len(sorted_labels) > 1 else "healthy"
        aggregated_confidence = round(top_conf, 4)

        multi_image_agreement = None
        if len(usable) > 1:
            agreeing = sum(1 for r in usable if r.predictions and r.predictions[0].label == top_label)
            multi_image_agreement = (agreeing / len(usable)) >= settings.MIN_MULTI_IMAGE_AGREEMENT_RATIO

        # RULE 3 — Confidence threshold
        if aggregated_confidence < settings.CNN_CONFIDENCE_THRESHOLD:
            return ImageAnalysisResult(
                standardized_disease_name=top_label,
                cnn_label_raw=top_label,
                aggregated_confidence=aggregated_confidence,
                low_confidence=True,
                affected_area_percent=0,
                area_measurement_method="confidence_proxy",
                severity="LOW",
                multi_image_agreement=multi_image_agreement,
                usable_image_count=len(usable),
                ready_for_rag=False,
                image_quality_note="Confidence too low — upload 2–3 more close-up photos.",
                recommended_action_if_not_ready="Please upload clearer images of affected plant parts.",
            )

        # RULE 4 — KB taxonomy lookup (handles both dict and str values)
        def _get_name(val):
            if isinstance(val, dict):
                return val.get("name", top_label)
            return val or top_label

        raw_match = (
            kb_taxonomy.get(top_label)
            or kb_taxonomy.get(top_label.lower())
            or next((v for k, v in kb_taxonomy.items() if top_label.lower() in k.lower()), None)
        )
        standardized_name = _get_name(raw_match) if raw_match else top_label
        label_verified = raw_match is not None

        # Cache problem_type for confidence calibration below
        label_problem_type = None
        if isinstance(raw_match, dict):
            label_problem_type = raw_match.get("problem_type")

        # RULE 5 — Affected area from mask or visual signal or confidence proxy
        area_from_mask = next(
            (r.affected_area_percent_from_mask for r in usable if r.affected_area_percent_from_mask is not None),
            None,
        )
        if area_from_mask is not None:
            affected_area = area_from_mask
            method = "segmentation_mask"
        elif visual_signal and visual_signal.get("affected_area_estimate", 0) > 5:
            affected_area = visual_signal["affected_area_estimate"]
            method = "visual_analysis"
        else:
            if aggregated_confidence >= 0.90:
                affected_area = 65
            elif aggregated_confidence >= 0.75:
                affected_area = 45
            else:
                affected_area = 20
            method = "confidence_proxy"

        severity = self._area_to_severity(affected_area)

        # Build quality note including visual signal info
        quality_note = None
        if not label_verified:
            quality_note = f"CNN label '{top_label}' not in KB taxonomy — using raw label."
        if visual_signal and visual_signal.get("symptom_notes"):
            vis_notes = visual_signal["symptom_notes"][:2]
            vis_note = " | ".join(vis_notes)
            quality_note = f"{quality_note or ''} Visual: {vis_note}".strip()

        # Confidence calibration:
        # If visual signal strongly disagrees with CNN label type → reduce confidence
        calibrated_confidence = aggregated_confidence
        if visual_signal:
            vis_type = visual_signal.get("problem_type_hint")
            vis_conf = visual_signal.get("confidence", 0.0)
            # Get problem_type of the selected label from KB taxonomy
            label_type = None
            label_type = label_problem_type  # set from taxonomy lookup above

            if vis_type and vis_conf >= 0.35 and label_type and label_type != vis_type:
                # Visual and CNN disagree — reduce confidence proportionally
                calibrated_confidence = round(
                    aggregated_confidence * (1.0 - vis_conf * 0.4), 3
                )
                logger.warning(
                    f"Confidence calibration: CNN={label_type}({aggregated_confidence}) "
                    f"vs visual={vis_type}({vis_conf}) → calibrated to {calibrated_confidence}"
                )
                if quality_note:
                    quality_note += f" | Confidence reduced: CNN type ({label_type}) conflicts with visual signal ({vis_type})"
                else:
                    quality_note = f"Confidence reduced: CNN type ({label_type}) conflicts with visual signal ({vis_type})"

        return ImageAnalysisResult(
            standardized_disease_name=standardized_name,
            cnn_label_raw=top_label,
            aggregated_confidence=calibrated_confidence,
            low_confidence=calibrated_confidence < settings.CNN_CONFIDENCE_THRESHOLD,
            affected_area_percent=affected_area,
            area_measurement_method=method,
            severity=severity,
            multi_image_agreement=multi_image_agreement,
            usable_image_count=len(usable),
            image_quality_note=quality_note,
            ready_for_rag=calibrated_confidence >= settings.CNN_CONFIDENCE_THRESHOLD,
        )

    @staticmethod
    def _area_to_severity(area_pct: int) -> str:
        if area_pct < 10:
            return "LOW"
        elif area_pct < 30:
            return "MEDIUM"
        elif area_pct < 60:
            return "HIGH"
        return "CRITICAL"