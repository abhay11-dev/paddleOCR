import logging
from typing import Tuple, Dict

logger = logging.getLogger(__name__)


class DocumentClassifier:
    """Advanced document classification with confidence scoring."""

    DOCUMENT_PATTERNS = {
        "uae_emirates_id": {
            "keywords": [
                "resident identity card",
                "federal authority for identity",
                "united arab emirates",
                "id number",
                "emirates id",
                "uae id",
                "united arab emirates identity",
            ],
            "confidence_base": 0.95,
            "priority": 1
        },
        "passport": {
            "keywords": [
                "passport",
                "travel document",
                "passport number",
                "issuing country",
            ],
            "confidence_base": 0.9,
            "priority": 2
        },
        "invoice": {
            "keywords": [
                "invoice",
                "invoice number",
                "amount due",
                "total amount",
                "billing date",
                "payment due",
            ],
            "confidence_base": 0.85,
            "priority": 3
        },
        "bank_statement": {
            "keywords": [
                "bank statement",
                "account statement",
                "statement of account",
                "transaction history",
                "balance",
                "statement period",
            ],
            "confidence_base": 0.85,
            "priority": 4
        },
        "driving_license": {
            "keywords": [
                "driving license",
                "driver's license",
                "license number",
                "driving permit",
                "valid until",
            ],
            "confidence_base": 0.9,
            "priority": 5
        },
        "visa": {
            "keywords": [
                "visa",
                "visa number",
                "visa type",
                "entry stamp",
                "valid from",
                "valid until",
            ],
            "confidence_base": 0.88,
            "priority": 6
        },
        "check": {
            "keywords": [
                "check",
                "cheque",
                "pay to the order of",
                "routing number",
                "account number",
            ],
            "confidence_base": 0.92,
            "priority": 7
        },
        "receipt": {
            "keywords": [
                "receipt",
                "transaction",
                "payment received",
                "reference number",
                "receipt date",
            ],
            "confidence_base": 0.85,
            "priority": 8
        },
        "contract": {
            "keywords": [
                "agreement",
                "contract",
                "terms and conditions",
                "signature",
                "dated",
            ],
            "confidence_base": 0.8,
            "priority": 9
        }
    }

    @classmethod
    def classify_document(cls, text: str) -> Tuple[str, Dict]:
        """
        Classify document type with confidence scoring.
        
        Args:
            text: Full document text
            
        Returns:
            Tuple of (document_type, classification_result)
        """
        if not text or not isinstance(text, str):
            return "unknown", {
                "type": "unknown",
                "confidence": 0.0,
                "matched_keywords": [],
                "classification_details": "Invalid input"
            }

        text_lower = text.lower()
        scores = {}

        # Calculate confidence for each document type
        for doc_type, config in cls.DOCUMENT_PATTERNS.items():
            matched_keywords = []
            keyword_matches = 0

            for keyword in config["keywords"]:
                if keyword.lower() in text_lower:
                    matched_keywords.append(keyword)
                    keyword_matches += 1

            if keyword_matches > 0:
                # Calculate confidence based on keyword matches
                match_ratio = keyword_matches / len(config["keywords"])
                confidence = config["confidence_base"] * match_ratio
                scores[doc_type] = {
                    "confidence": confidence,
                    "matched_keywords": matched_keywords,
                    "priority": config["priority"],
                    "keyword_match_ratio": round(match_ratio, 3)
                }

        if not scores:
            return "unknown", {
                "type": "unknown",
                "confidence": 0.0,
                "matched_keywords": [],
                "classification_details": "No matching document type found",
                "all_scores": scores
            }

        # Sort by confidence and priority
        sorted_results = sorted(
            scores.items(),
            key=lambda x: (-x[1]["confidence"], x[1]["priority"])
        )

        best_match, best_score = sorted_results[0]
        best_score["type"] = best_match
        best_score["all_matches"] = sorted_results

        return best_match, best_score


# Legacy function for backward compatibility
def classify_document(text: str) -> str:
    """Classify document and return type string."""
    doc_type, _ = DocumentClassifier.classify_document(text)
    return doc_type