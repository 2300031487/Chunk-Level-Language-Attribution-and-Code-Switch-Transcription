"""Phase D: Confidence Calibration and Uncertainty Estimation.

This module provides a deterministic calibration layer to map raw heuristic 
confidence scores to empirical probabilities of correctness using Platt scaling 
(Logistic Regression).
"""

from dataclasses import dataclass
from typing import Any, List, Dict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

@dataclass
class CalibrationConfig:
    """Configuration for confidence calibration and abstention."""
    review_threshold: float = 0.5
    acceptance_threshold: float = 0.8
    num_reliability_bins: int = 10
    random_seed: int = 42

class ConfidenceCalibrator:
    def __init__(self, config: CalibrationConfig = None):
        self.config = config or CalibrationConfig()
        self.model = LogisticRegression(random_state=self.config.random_seed)
        self.is_fitted = False

    def fit(self, raw_confidences: List[float], correctness: List[int]):
        """Fit the Platt scaling calibration model."""
        if not raw_confidences:
            return
            
        X = np.array(raw_confidences).reshape(-1, 1)
        y = np.array(correctness)
        
        # We need at least one sample of each class (0 and 1) to fit logistic regression
        if len(np.unique(y)) > 1:
            self.model.fit(X, y)
            # Enforce monotonicity: higher raw confidence must not yield lower calibrated confidence
            if self.model.coef_[0][0] < 0:
                # If negative, small-sample noise inverted the signal. Fallback to uninformative mapping.
                self.model.coef_[0][0] = 1e-5
            self.is_fitted = True
        else:
            self.is_fitted = False

    def calibrate(self, raw_confidence: float) -> float:
        """Map raw confidence to a calibrated correctness probability."""
        # Ensure input is within [0, 1] range conceptually
        raw_confidence = max(0.0, min(1.0, raw_confidence))
        if not self.is_fitted:
            return raw_confidence
            
        X = np.array([[raw_confidence]])
        prob = self.model.predict_proba(X)[0][1]
        return float(prob)
        
    def process_token(self, token_record: Dict[str, Any]) -> Dict[str, Any]:
        """Produce a calibrated output record preserving all metadata."""
        # Check both potential keys for V2 compatibility
        raw_conf = token_record.get("attribution_confidence", token_record.get("confidence", 0.0))
        
        calib_conf = self.calibrate(raw_conf)
        uncertainty = 1.0 - calib_conf
        
        accepted = calib_conf >= self.config.acceptance_threshold
        review_required = calib_conf < self.config.review_threshold
        
        out = dict(token_record)
        out["raw_confidence"] = raw_conf
        out["calibrated_confidence"] = calib_conf
        out["uncertainty"] = uncertainty
        out["accepted"] = accepted
        out["review_required"] = review_required
        
        return out

def calculate_ece(y_true: List[int], y_prob: List[float], num_bins: int = 10) -> float:
    """Calculate Expected Calibration Error (ECE)."""
    if not y_true:
        return 0.0
        
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    binned = np.digitize(y_prob, bins) - 1
    
    ece = 0.0
    total_samples = len(y_true)
    
    for i in range(num_bins):
        bin_mask = (binned == i)
        if bin_mask.sum() > 0:
            bin_accuracy = y_true[bin_mask].mean()
            bin_confidence = y_prob[bin_mask].mean()
            bin_weight = bin_mask.sum() / total_samples
            ece += bin_weight * np.abs(bin_accuracy - bin_confidence)
            
    return float(ece)

def calculate_brier_score(y_true: List[int], y_prob: List[float]) -> float:
    """Calculate Brier score (mean squared error of probability)."""
    if not y_true:
        return 0.0
    return float(brier_score_loss(y_true, y_prob))

def generate_reliability_data(y_true: List[int], y_prob: List[float], num_bins: int = 10) -> List[Dict[str, Any]]:
    """Generate structured reliability data for charting."""
    if not y_true:
        return []
        
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    binned = np.digitize(y_prob, bins) - 1
    
    reliability = []
    for i in range(num_bins):
        bin_mask = (binned == i)
        count = int(bin_mask.sum())
        if count > 0:
            bin_accuracy = float(y_true[bin_mask].mean())
            bin_confidence = float(y_prob[bin_mask].mean())
            gap = float(np.abs(bin_accuracy - bin_confidence))
        else:
            bin_accuracy = 0.0
            bin_confidence = 0.0
            gap = 0.0
            
        reliability.append({
            "bin_lower": float(bins[i]),
            "bin_upper": float(bins[i+1]),
            "count": count,
            "mean_confidence": bin_confidence,
            "empirical_accuracy": bin_accuracy,
            "gap": gap
        })
        
    return reliability
