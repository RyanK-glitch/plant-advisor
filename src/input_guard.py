import numpy as np

from src.labels import parse_prediction
from src.reliability import LogitCapture, ReliabilityGate


class InputGuard:
    """Looks the photo over before we give any advice.

    The checks run in this order, and failing any one of them stops the advice:
        1. UNKNOWN_INPUT  - the photo's features are far from every training image (kNN distance),
                            e.g. a different crop, a disease we never trained on, or not a leaf at all
        2. CROP_MISMATCH  - the crop the farmer picked gets less than half of the model's probability
        3. LOW_CONFIDENCE - the calibrated confidence is under the abstention threshold
    Checks 1 and 3 only switch on once models/reliability.json exists. Until
    calibration_abstention.py has been run, the app behaves exactly as it did before they existed.
    """

    OK = "OK"
    CROP_MISMATCH = "CROP_MISMATCH"
    UNKNOWN_INPUT = ReliabilityGate.UNKNOWN_INPUT
    LOW_CONFIDENCE = ReliabilityGate.LOW_CONFIDENCE

    # The farmer's chosen crop needs at least half of the model's probability, otherwise we flag a mismatch
    CROP_MASS_MIN = 0.5

    def __init__(self, model, gate="auto", model_path=None):
        self.model = model
        self.class_keys = [parse_prediction(model.names[i]) for i in range(len(model.names))]
        self.class_crops = np.array([crop for crop, _ in self.class_keys])
        self.gate = ReliabilityGate.load_if_available(model_path=model_path) if gate == "auto" else gate
        self.capture = LogitCapture(model) if self.gate is not None else None

    def crop_mass(self, probs):
        return {crop: float(probs[self.class_crops == crop].sum()) for crop in dict.fromkeys(self.class_crops)}

    def _probabilities(self, image):
        if self.capture is None:
            probs = self.model(image, verbose=False)[0].probs.data.float().cpu().numpy()
            return probs, probs, None
        self.capture.sync()
        raw = self.model(image, verbose=False)[0].probs.data.float().cpu().numpy()
        logits, features = self.capture.pop()
        return self.gate.calibrated(logits[0]), raw, features[0]

    def analyse(self, image, crop=None):
        probs, raw_probs, feature = self._probabilities(image)
        masses = self.crop_mass(probs)
        likely_crop = max(masses, key=masses.get)
        result = {"crop_mass": masses, "likely_crop": likely_crop, "calibrated": self.gate is not None}

        if self.gate is not None:
            unknown, knn_score = self.gate.is_unknown(feature)
            result["knn_score"] = knn_score
            if unknown:
                return {**result, "status": self.UNKNOWN_INPUT}

        if crop and masses.get(crop, 0.0) < self.CROP_MASS_MIN:
            return {**result, "status": self.CROP_MISMATCH, "selected_crop": crop}

        # Zero out the other crops' classes and rescale, so the answer is always one of this crop's diseases
        allowed = self.class_crops == crop if crop else np.ones(len(probs), dtype=bool)
        restricted = np.where(allowed, probs, 0.0)
        restricted = restricted / restricted.sum()
        order = np.argsort(-restricted)
        top = int(order[0])
        crop_key, disease_key = self.class_keys[top]

        result = {
            **result,
            "status": self.OK,
            "label": self.model.names[top],
            "crop": crop_key,
            "disease_key": disease_key,
            "confidence": float(restricted[top]),
            "raw_confidence": float(raw_probs[top]),
            "alternatives": [(self.class_keys[i][1], float(restricted[i])) for i in order[1:3] if restricted[i] > 0],
        }

        if self.gate is not None and result["confidence"] < self.gate.threshold(crop_selected=bool(crop)):
            result["status"] = self.LOW_CONFIDENCE
            result["threshold"] = self.gate.threshold(crop_selected=bool(crop))
        return result
