from paddleocr import PaddleOCR
import logging
import numpy as np
from typing import List, Dict, Any, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCREngine:
    """Advanced OCR Engine with layout analysis and confidence filtering."""

    def __init__(self, lang="en", confidence_threshold=0.5):
        """
        Initialize OCR Engine.
        
        Args:
            lang: Language code (default: "en")
            confidence_threshold: Minimum confidence score to include text (0-1)
        """
        try:
            self.ocr = PaddleOCR(use_angle_cls=True, lang=lang)
            self.confidence_threshold = confidence_threshold
            self.lang = lang
            logger.info(f"OCR Engine initialized for language: {lang}")
        except Exception as e:
            logger.error(f"Failed to initialize OCR Engine: {e}")
            raise

    def extract_text(self, image_path: str, min_confidence: float = None) -> List[Dict[str, Any]]:
        """
        Extract text from image with advanced features.
        
        Args:
            image_path: Path to image file
            min_confidence: Override default confidence threshold
            
        Returns:
            List of extracted text with metadata
        """
        try:
            result = self.ocr.ocr(image_path)
            extracted = []

            if not result or not result[0]:
                logger.warning(f"No text detected in {image_path}")
                return extracted

            threshold = min_confidence if min_confidence else self.confidence_threshold

            for line_idx, line in enumerate(result[0]):
                box = line[0]
                text = line[1][0]
                confidence = float(line[1][1])

                # Filter by confidence
                if confidence < threshold:
                    continue

                # Calculate bounding box properties
                box_coords = np.array(box, dtype=np.float32)
                x_coords = box_coords[:, 0]
                y_coords = box_coords[:, 1]

                bbox_info = {
                    "top_left": [float(x_coords.min()), float(y_coords.min())],
                    "bottom_right": [float(x_coords.max()), float(y_coords.max())],
                    "width": float(x_coords.max() - x_coords.min()),
                    "height": float(y_coords.max() - y_coords.min()),
                    "vertices": [[float(x), float(y)] for x, y in box]
                }

                extracted.append({
                    "line_id": line_idx,
                    "text": text.strip(),
                    "confidence": confidence,
                    "bounding_box": bbox_info,
                    "character_count": len(text.strip()),
                    "language": self.lang
                })

            logger.info(f"Extracted {len(extracted)} text blocks from {image_path}")
            return extracted

        except Exception as e:
            logger.error(f"Error extracting text from {image_path}: {e}")
            return []

    def extract_structured_data(self, image_path: str, min_confidence: float = None) -> Dict[str, Any]:
        """
        Extract structured data with layout analysis.
        
        Args:
            image_path: Path to image file.
            min_confidence: Override default confidence threshold
            
        Returns:
            Structured extraction result with layout analysis
        """
        extracted = self.extract_text(image_path, min_confidence)

        if not extracted:
            return {
                "success": False,
                "message": "No text extracted",
                "text_blocks": [],
                "layout_analysis": {}
            }

        # Perform layout analysis
        layout = self._analyze_layout(extracted)

        # Merge text while preserving order
        full_text = " ".join([block["text"] for block in extracted])

        return {
            "success": True,
            "full_text": full_text,
            "text_blocks": extracted,
            "layout_analysis": layout,
            "total_confidence": round(
                sum(b["confidence"] for b in extracted) / len(extracted), 4
            ),
            "block_count": len(extracted)
        }

    def _analyze_layout(self, blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze text layout and spatial distribution.
        
        Args:
            blocks: List of extracted text blocks
            
        Returns:
            Layout analysis metrics
        """
        if not blocks:
            return {}

        y_positions = [b["bounding_box"]["top_left"][1] for b in blocks]
        x_positions = [b["bounding_box"]["top_left"][0] for b in blocks]

        # Detect text lines based on Y-coordinate clustering
        sorted_blocks = sorted(enumerate(blocks), key=lambda x: y_positions[x[0]])
        lines = []
        current_line = []
        tolerance = 10  # pixels

        for idx, block in sorted_blocks:
            if not current_line:
                current_line = [idx]
            else:
                last_y = y_positions[current_line[-1]]
                current_y = block["bounding_box"]["top_left"][1]
                if abs(current_y - last_y) < tolerance:
                    current_line.append(idx)
                else:
                    lines.append(current_line)
                    current_line = [idx]

        if current_line:
            lines.append(current_line)

        return {
            "detected_lines": len(lines),
            "min_y": float(min(y_positions)),
            "max_y": float(max(y_positions)),
            "min_x": float(min(x_positions)),
            "max_x": float(max(x_positions)),
            "text_line_groups": lines
        }