import logging
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


def merge_text(ocr_output: List) -> str:
    """
    Merge OCR output lines into a single text string.
    
    Args:
        ocr_output: List of OCR extracted blocks
        
    Returns:
        Merged text string
    """
    lines = []

    if isinstance(ocr_output, list):
        for item in ocr_output:
            if isinstance(item, dict):
                # If item has "text" key (from structured extraction)
                if "text" in item:
                    lines.append(item["text"])
            elif isinstance(item, (list, tuple)) and len(item) > 0:
                # Old format: [box, [text, confidence]]
                if isinstance(item[1], (list, tuple)) and len(item[1]) > 0:
                    lines.append(item[1][0])

    return " ".join(lines)


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep common punctuation
    text = re.sub(r'[^\w\s\-.,:/()]', '', text)
    return text.strip()


def extract_lines(text: str) -> List[str]:
    """
    Extract individual lines from text.
    
    Args:
        text: Input text
        
    Returns:
        List of individual lines
    """
    return [line.strip() for line in text.split('\n') if line.strip()]


def normalize_spacing(text: str) -> str:
    """
    Normalize spacing in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized spacing
    """
    # Remove multiple spaces
    text = re.sub(r' {2,}', ' ', text)
    # Remove spaces before punctuation
    text = re.sub(r' ([.,;:!?])', r'\1', text)
    return text.strip()


def extract_numbers(text: str) -> List[str]:
    """
    Extract all numbers from text.
    
    Args:
        text: Input text
        
    Returns:
        List of numbers found
    """
    return re.findall(r'\d+(?:[.,]\d+)?', text)


def extract_emails(text: str) -> List[str]:
    """
    Extract email addresses from text.
    
    Args:
        text: Input text
        
    Returns:
        List of email addresses
    """
    return re.findall(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        text
    )


def extract_phone_numbers(text: str) -> List[str]:
    """
    Extract phone numbers from text.
    
    Args:
        text: Input text
        
    Returns:
        List of phone numbers
    """
    patterns = [
        r'\+?[\d\s\-\(\)]{10,}',  # Generic phone pattern
        r'(?:\+\d{1,3})?\s?\d{2,4}\s?\d{2,4}\s?\d{4,5}',  # Formatted
    ]
    
    phone_numbers = []
    for pattern in patterns:
        phone_numbers.extend(re.findall(pattern, text))
    
    return list(set(phone_numbers))  # Remove duplicates


def extract_urls(text: str) -> List[str]:
    """
    Extract URLs from text.
    
    Args:
        text: Input text
        
    Returns:
        List of URLs
    """
    return re.findall(
        r'https?://[^\s]+|www\.[^\s]+',
        text
    )


def group_text_blocks_by_proximity(
    blocks: List[Dict[str, Any]], 
    distance_threshold: int = 20
) -> List[List[Dict]]:
    """
    Group text blocks by spatial proximity.
    
    Args:
        blocks: List of text blocks with bounding boxes
        distance_threshold: Maximum distance between blocks to group
        
    Returns:
        List of grouped text blocks
    """
    if not blocks:
        return []

    # Sort blocks by position (top-left to bottom-right)
    sorted_blocks = sorted(
        blocks,
        key=lambda b: (
            b["bounding_box"]["top_left"][1],  # Y coordinate
            b["bounding_box"]["top_left"][0]   # X coordinate
        )
    )

    groups = []
    current_group = [sorted_blocks[0]]

    for i in range(1, len(sorted_blocks)):
        current_block = sorted_blocks[i]
        last_block = current_group[-1]

        # Calculate distance
        current_y = current_block["bounding_box"]["top_left"][1]
        last_y = last_block["bounding_box"]["bottom_right"][1]
        distance = current_y - last_y

        if distance <= distance_threshold:
            current_group.append(current_block)
        else:
            groups.append(current_group)
            current_group = [current_block]

    if current_group:
        groups.append(current_group)

    return groups


def calculate_text_statistics(text: str) -> Dict[str, Any]:
    """
    Calculate text statistics.
    
    Args:
        text: Input text
        
    Returns:
        Dictionary of text statistics
    """
    words = text.split()
    
    return {
        "character_count": len(text),
        "word_count": len(words),
        "line_count": text.count('\n') + 1,
        "average_word_length": round(
            len(text) / len(words), 2
        ) if words else 0,
        "unique_words": len(set(w.lower() for w in words)),
        "has_numbers": bool(re.search(r'\d', text)),
        "has_special_chars": bool(re.search(r'[^\w\s]', text)),
    }


def filter_text_by_confidence(
    blocks: List[Dict[str, Any]], 
    min_confidence: float = 0.5
) -> List[Dict[str, Any]]:
    """
    Filter text blocks by confidence score.
    
    Args:
        blocks: List of text blocks
        min_confidence: Minimum confidence threshold
        
    Returns:
        Filtered list of blocks
    """
    return [
        block for block in blocks 
        if block.get("confidence", 0) >= min_confidence
    ]