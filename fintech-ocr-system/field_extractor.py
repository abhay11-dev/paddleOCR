import re
import logging
from typing import Dict, List, Any, Tuple

logger = logging.getLogger(__name__)


class FieldExtractor:
    """Advanced field extraction with multiple strategies and confidence scoring."""

    # Define field patterns and extraction strategies
    FIELD_PATTERNS = {
        "emirates_id": {
            "patterns": [
                r'\b\d{3}-\d{4}-\d{7}-\d\b',  # Standard format
                r'ID[:\s]+(\d{3}-\d{4}-\d{7}-\d)',
                r'Card\s+ID[:\s]*(\d{3}-\d{4}-\d{7}-\d)',
            ],
            "confidence_boost": 1.0
        },
        "passport": {
            "patterns": [
                r'\b[A-Z]{1,2}\d{6,8}\b',  # Generic passport
                r'PASSPORT[:\s]+([A-Z0-9]+)',
                r'Passport\s+Number[:\s]*([A-Z0-9]+)',
            ],
            "confidence_boost": 0.9
        },
        "name": {
            "patterns": [
                r'(?:Name|FULL NAME|Full Name)[:\s]+([A-Za-z\s]+?)(?=\n|$|[A-Z]{2,})',
                r'^([A-Z][a-z]+\s[A-Z][a-z]+(?:\s[A-Z][a-z]+)*)',
                r'(?:Given Names?|First Name)[:\s]+([A-Za-z\s]+)',
            ],
            "confidence_boost": 0.8
        },
        "dob": {
            "patterns": [
                r'(?:DOB|Date of Birth)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
                r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b',
                r'(?:Born|Birth Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
            ],
            "confidence_boost": 0.85
        },
        "nationality": {
            "patterns": [
                r'(?:Nationality|Nationality:)[:\s]*([A-Za-z\s]+?)(?=\n|$)',
                r'(?:Nationality|National)[:\s]*([A-Za-z]+)',
            ],
            "confidence_boost": 0.8
        },
        "expiry_date": {
            "patterns": [
                r'(?:Expiry|Expires?|Valid Until|Until)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
                r'(?:Expiration Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
            ],
            "confidence_boost": 0.85
        },
        "email": {
            "patterns": [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                r'(?:Email|E-Mail)[:\s]*([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})',
            ],
            "confidence_boost": 0.95
        },
        "phone": {
            "patterns": [
                r'(?:\+?\d{1,3}[-.\s]?)?\d{2,4}[-.\s]?\d{2,4}[-.\s]?\d{4,5}',
                r'(?:Phone|Tel|Mobile)[:\s]*([\d\s\-\+\(\)]+)',
            ],
            "confidence_boost": 0.9
        }
    }

    @classmethod
    def extract_fields(cls, text: str, text_blocks: List[Dict] = None) -> Dict[str, Any]:
        """
        Extract fields using multiple strategies.
        
        Args:
            text: Full merged text from document
            text_blocks: Optional list of individual text blocks with bounding boxes
            
        Returns:
            Dictionary of extracted fields with confidence scores
        """
        data = {}
        extraction_details = []

        for field_name, field_config in cls.FIELD_PATTERNS.items():
            for pattern in field_config["patterns"]:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    # Extract the matched group or the whole match
                    extracted_value = match.group(1) if match.groups() else match.group(0)
                    extracted_value = extracted_value.strip()

                    if extracted_value:
                        confidence = field_config["confidence_boost"]
                        
                        # Boost confidence if found in document title/header area
                        if text_blocks:
                            confidence = cls._boost_confidence_by_position(
                                extracted_value, text_blocks, confidence
                            )

                        data[field_name] = {
                            "value": extracted_value,
                            "confidence": round(confidence, 3),
                            "pattern_index": field_config["patterns"].index(pattern),
                            "pattern": pattern
                        }

                        extraction_details.append({
                            "field": field_name,
                            "value": extracted_value,
                            "confidence": round(confidence, 3),
                            "method": "regex"
                        })
                        break

        return {
            "fields": data,
            "extraction_details": extraction_details,
            "total_fields_found": len(data),
            "average_confidence": round(
                sum(f["confidence"] for f in data.values()) / len(data), 3
            ) if data else 0.0
        }

    @classmethod
    def _boost_confidence_by_position(
        cls, value: str, text_blocks: List[Dict], base_confidence: float
    ) -> float:
        """
        Boost confidence score based on block position in document.
        Top portion usually has more structured data.
        """
        for block in text_blocks[:10]:  # Check first 10 blocks
            if value.lower() in block.get("text", "").lower():
                y_position = block["bounding_box"]["top_left"][1]
                # Boost if in upper portion (y < 0.3 of page height)
                if y_position < 300:  # Assuming standard page height
                    return min(1.0, base_confidence + 0.1)
        return base_confidence

    @classmethod
    def extract_table_fields(cls, text_blocks: List[Dict]) -> Dict[str, Any]:
        """
        Extract fields from tabular data.
        
        Args:
            text_blocks: List of text blocks with bounding box info
            
        Returns:
            Table structure analysis
        """
        if not text_blocks:
            return {}

        # Group blocks by proximity
        rows = cls._group_blocks_into_rows(text_blocks)
        
        return {
            "table_detected": len(rows) > 0,
            "row_count": len(rows),
            "rows": rows
        }

    @classmethod
    def _group_blocks_into_rows(cls, blocks: List[Dict], y_tolerance: int = 15) -> List[List[Dict]]:
        """
        Group text blocks into rows based on Y-position.
        """
        if not blocks:
            return []

        sorted_blocks = sorted(blocks, key=lambda b: b["bounding_box"]["top_left"][1])
        rows = []
        current_row = []

        for block in sorted_blocks:
            if not current_row:
                current_row = [block]
            else:
                last_y = current_row[-1]["bounding_box"]["top_left"][1]
                current_y = block["bounding_box"]["top_left"][1]
                
                if abs(current_y - last_y) < y_tolerance:
                    current_row.append(block)
                else:
                    rows.append(current_row)
                    current_row = [block]

        if current_row:
            rows.append(current_row)

        return rows

    @classmethod
    def validate_field(cls, field_name: str, value: str) -> Tuple[bool, str]:
        """
        Validate extracted field format.
        
        Returns:
            Tuple of (is_valid, message)
        """
        validators = {
            "emirates_id": lambda v: bool(re.match(r'^\d{3}-\d{4}-\d{7}-\d$', v)),
            "email": lambda v: bool(re.match(r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$', v)),
            "phone": lambda v: len(v) >= 10,
            "dob": lambda v: bool(re.match(r'^\d{1,2}[/-]\d{1,2}[/-]\d{4}$', v)),
        }

        if field_name not in validators:
            return True, "No validation rule"

        is_valid = validators[field_name](value)
        message = "Valid" if is_valid else f"Invalid {field_name} format"
        return is_valid, message


# Legacy function for backward compatibility
def extract_fields(text: str) -> Dict[str, Any]:
    """Wrapper for backward compatibility."""
    result = FieldExtractor.extract_fields(text)
    return result["fields"]