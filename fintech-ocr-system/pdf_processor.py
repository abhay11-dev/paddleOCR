import logging
import os
from pathlib import Path
from typing import List, Optional
from pdf2image import convert_from_path

logger = logging.getLogger(__name__)


def pdf_to_images(
    pdf_path: str, 
    output_dir: str = None,
    dpi: int = 300,
    fmt: str = "png"
) -> List[str]:
    """
    Convert PDF pages to images.
    
    Args:
        pdf_path: Path to PDF file
        output_dir: Optional directory to save images (default: temp)
        dpi: Resolution in DPI (default: 300)
        fmt: Image format - 'png' or 'jpg' (default: 'png')
        
    Returns:
        List of image file paths
    """
    try:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Converting PDF to images: {pdf_path}")

        # Convert PDF to images
        pages = convert_from_path(pdf_path, dpi=dpi, fmt=fmt)
        logger.info(f"Successfully converted {len(pages)} pages")

        # Create output directory if specified
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        else:
            output_dir = "temp"
            Path(output_dir).mkdir(exist_ok=True)

        image_paths = []

        for i, page in enumerate(pages, 1):
            filename = f"{Path(pdf_path).stem}_page_{i:03d}.{fmt}"
            filepath = os.path.join(output_dir, filename)

            page.save(filepath, format=fmt.upper())
            image_paths.append(filepath)
            logger.info(f"Saved page {i} to {filepath}")

        return image_paths

    except FileNotFoundError as e:
        logger.error(f"File error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error converting PDF: {e}")
        raise


def clean_temp_images(image_paths: List[str]) -> None:
    """
    Clean up temporary image files.
    
    Args:
        image_paths: List of image file paths to delete
    """
    for image_path in image_paths:
        try:
            if os.path.exists(image_path):
                os.remove(image_path)
                logger.info(f"Deleted temporary image: {image_path}")
        except Exception as e:
            logger.warning(f"Failed to delete {image_path}: {e}")


def get_pdf_info(pdf_path: str) -> dict:
    """
    Get basic information about a PDF file.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Dictionary with PDF information
    """
    try:
        if not os.path.exists(pdf_path):
            return {
                "error": f"File not found: {pdf_path}",
                "path": pdf_path
            }

        file_stat = os.stat(pdf_path)
        pages = convert_from_path(pdf_path)

        return {
            "path": pdf_path,
            "filename": os.path.basename(pdf_path),
            "size_bytes": file_stat.st_size,
            "size_mb": round(file_stat.st_size / (1024 * 1024), 2),
            "page_count": len(pages),
            "exists": True
        }

    except Exception as e:
        logger.error(f"Error getting PDF info: {e}")
        return {
            "error": str(e),
            "path": pdf_path
        }