import json
import logging
import os
from datetime import datetime
from pathlib import Path

from ocr_engine import OCREngine
from doc_classifier import classify_document
from field_extractor import FieldExtractor
from pdf_processor import pdf_to_images
from utils import merge_text

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize OCR Engine globally
ocr = None


def initialize_ocr(lang="en", confidence_threshold=0.5):
    """Initialize OCR engine."""
    global ocr
    try:
        ocr = OCREngine(lang=lang, confidence_threshold=confidence_threshold)
        logger.info("OCR Engine initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize OCR Engine: {e}")
        raise


def process_image(image_path: str, min_confidence: float = 0.5) -> dict:
    """
    Process a single image and extract structured data.
    
    Args:
        image_path: Path to the image file
        min_confidence: Minimum confidence threshold
        
    Returns:
        Dictionary containing OCR results and extracted fields
    """
    if not ocr:
        raise RuntimeError("OCR Engine not initialized. Call initialize_ocr() first.")

    logger.info(f"Processing image: {image_path}")

    try:
        if not os.path.exists(image_path):
            return {
                "success": False,
                "error": f"File not found: {image_path}",
                "file": image_path
            }

        # Extract text with layout analysis
        structured_data = ocr.extract_structured_data(image_path, min_confidence)

        if not structured_data["success"]:
            return {
                "success": False,
                "error": structured_data.get("message", "Failed to extract text"),
                "file": image_path
            }

        # Classify document type
        doc_type = classify_document(structured_data["full_text"])

        # Extract fields
        field_extraction = FieldExtractor.extract_fields(
            structured_data["full_text"],
            structured_data["text_blocks"]
        )

        # Create simple key-value pairs for extracted fields
        simple_fields = {}
        for field_name, field_info in field_extraction["fields"].items():
            # Extract just the value from the field info
            simple_fields[field_name] = field_info["value"]

        return {
            "success": True,
            "file": image_path,
            "document_type": doc_type,
            "extracted_data": simple_fields
        }

    except Exception as e:
        logger.error(f"Error processing image {image_path}: {e}")
        return {
            "success": False,
            "error": str(e),
            "file": image_path
        }


def process_pdf(pdf_path: str, min_confidence: float = 0.5) -> dict:
    """
    Process a PDF file (converts to images first).
    
    Args:
        pdf_path: Path to PDF file
        min_confidence: Minimum confidence threshold
        
    Returns:
        Dictionary containing results for all pages
    """
    logger.info(f"Processing PDF: {pdf_path}")

    try:
        if not os.path.exists(pdf_path):
            return {
                "success": False,
                "error": f"File not found: {pdf_path}",
                "file": pdf_path
            }

        # Convert PDF to images
        image_paths = pdf_to_images(pdf_path)
        logger.info(f"Converted PDF to {len(image_paths)} pages")

        results = []
        for image_path in image_paths:
            result = process_image(image_path, min_confidence)
            results.append(result)
            # Clean up temporary image
            try:
                os.remove(image_path)
            except:
                pass

        # Return combined results from all pages
        if len(results) == 1:
            return results[0]
        
        return {
            "success": True,
            "file": pdf_path,
            "page_count": len(results),
            "pages": results
        }

    except Exception as e:
        logger.error(f"Error processing PDF {pdf_path}: {e}")
        return {
            "success": False,
            "error": str(e),
            "file": pdf_path
        }


def save_results(results: dict, output_path: str = None) -> str:
    """
    Save results to JSON file.
    
    Args:
        results: Results dictionary to save
        output_path: Optional custom output path
        
    Returns:
        Path to saved file
    """
    if output_path is None:
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(output_dir / f"ocr_results_{timestamp}.json")

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise


def main():
    """Main execution function."""
    logger.info("Starting OCR Processing System")

    # Initialize OCR engine
    initialize_ocr(lang="en", confidence_threshold=0.5)

    # Check for files in uploads directory
    uploads_dir = Path("uploads")
    if not uploads_dir.exists():
        logger.warning("uploads directory not found. Creating it...")
        uploads_dir.mkdir(exist_ok=True)
        logger.info("Please add images or PDFs to the uploads/ directory")
        return

    # Process all files in uploads directory
    all_results = {
        "results": []
    }

    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    pdf_extensions = {'.pdf'}

    files_found = False
    for file_path in sorted(uploads_dir.iterdir()):
        if not file_path.is_file():
            continue

        files_found = True
        logger.info(f"\nProcessing: {file_path.name}")

        try:
            if file_path.suffix.lower() in image_extensions:
                result = process_image(str(file_path))
            elif file_path.suffix.lower() in pdf_extensions:
                result = process_pdf(str(file_path))
            else:
                logger.warning(f"Unsupported file format: {file_path.suffix}")
                continue

            all_results["results"].append(result)

        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            all_results["results"].append({
                "success": False,
                "file": str(file_path),
                "error": str(e)
            })

    if not files_found:
        logger.warning("No image or PDF files found in uploads/ directory")
        return

    # Add metadata
    all_results["metadata"] = {
        "timestamp": datetime.now().isoformat(),
        "total_files": len(all_results["results"]),
        "successful": sum(1 for r in all_results["results"] if r.get("success")),
        "system": "Fintech OCR System v2.0"
    }

    # Save results
    output_file = save_results(all_results)
    logger.info(f"\n{'='*50}")
    logger.info(f"Processing complete! Results saved to: {output_file}")
    logger.info(f"{'='*50}")

    # Print summary
    print(f"\n✓ Total files processed: {all_results['metadata']['total_files']}")
    print(f"✓ Successful: {all_results['metadata']['successful']}")
    print(f"✓ Results saved to: {output_file}\n")

    # Print extracted data
    for i, result in enumerate(all_results["results"], 1):
        if result.get("success"):
            print(f"\n--- File {i}: {result['file']} ---")
            print(f"Document Type: {result.get('document_type', 'Unknown')}")
            print("\nExtracted Fields:")
            for key, value in result.get("extracted_data", {}).items():
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()