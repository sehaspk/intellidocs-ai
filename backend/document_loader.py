
from pathlib import Path

from pypdf import PdfReader
from docx import Document


# ============================================================
# CONFIGURATION
# ============================================================

MAX_DOCUMENT_SIZE_MB = 50
MAX_DOCUMENT_SIZE_BYTES = MAX_DOCUMENT_SIZE_MB * 1024 * 1024

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_document(file_path):
    """
    Validate a document before attempting to read it.
    """

    if not file_path:
        raise ValueError("No document path was provided.")

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document does not exist: {file_path.name}"
        )

    if not file_path.is_file():
        raise ValueError("The provided path is not a file.")

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported file format. Please upload a PDF or DOCX file."
        )

    file_size = file_path.stat().st_size

    if file_size == 0:
        raise ValueError("The uploaded document is empty.")

    if file_size > MAX_DOCUMENT_SIZE_BYTES:
        raise ValueError(
            f"Document exceeds the maximum allowed size of "
            f"{MAX_DOCUMENT_SIZE_MB} MB."
        )

    return file_path


# ============================================================
# PDF EXTRACTION
# ============================================================

def load_pdf(file_path):
    """
    Safely open a PDF and return its reader.
    """

    try:
        reader = PdfReader(str(file_path), strict=False)

        if reader.is_encrypted:
            try:
                result = reader.decrypt("")
            except Exception:
                result = 0

            if result == 0:
                raise ValueError(
                    "This PDF is password-protected. "
                    "Please upload an unprotected PDF."
                )

        if len(reader.pages) == 0:
            raise ValueError("The PDF contains no pages.")

        return reader

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to read the PDF. It may be corrupted or invalid. "
            f"Details: {error}"
        ) from error


# ============================================================
# DOCX EXTRACTION
# ============================================================

def load_docx(file_path):
    """
    Safely open a DOCX document.
    """

    try:
        return Document(str(file_path))

    except Exception as error:
        raise ValueError(
            f"Unable to read the DOCX document. "
            f"It may be corrupted or invalid. Details: {error}"
        ) from error


# ============================================================
# EXTRACT COMPLETE DOCUMENT TEXT
# ============================================================

def extract_text(file_path):
    """
    Extract all available text from a PDF or DOCX document.

    PDF:
        Includes page numbers in the extracted text.

    DOCX:
        Extracts paragraph text.
    """

    file_path = validate_document(file_path)

    text_parts = []

    if file_path.suffix.lower() == ".pdf":

        reader = load_pdf(file_path)

        for page_number, page in enumerate(reader.pages, start=1):

            try:
                page_text = page.extract_text() or ""

            except Exception as error:
                raise ValueError(
                    f"Failed to extract text from PDF page "
                    f"{page_number}. Details: {error}"
                ) from error

            if page_text.strip():
                text_parts.append(
                    f"Page {page_number}:\n{page_text}"
                )

    elif file_path.suffix.lower() == ".docx":

        document = load_docx(file_path)

        for paragraph in document.paragraphs:

            if paragraph.text.strip():
                text_parts.append(paragraph.text)

    extracted_text = "\n\n".join(text_parts).strip()

    if not extracted_text:
        raise ValueError(
            "No readable text was found in this document. "
            "It may be an image-only PDF or an empty document."
        )

    return extracted_text


# ============================================================
# EXTRACT PAGE-WISE DOCUMENT TEXT
# ============================================================

def extract_pages(file_path):
    """
    Extract document text while preserving page information.

    PDF:
        Returns one dictionary per non-empty page.

    DOCX:
        Returns one dictionary containing the full document text.
        Page number is None because DOCX does not have fixed pages.
    """

    file_path = validate_document(file_path)

    pages = []

    if file_path.suffix.lower() == ".pdf":

        reader = load_pdf(file_path)

        for page_number, page in enumerate(reader.pages, start=1):

            try:
                page_text = page.extract_text() or ""

            except Exception as error:
                raise ValueError(
                    f"Failed to extract text from PDF page "
                    f"{page_number}. Details: {error}"
                ) from error

            if page_text.strip():

                pages.append({
                    "page": page_number,
                    "text": page_text.strip()
                })

    elif file_path.suffix.lower() == ".docx":

        document = load_docx(file_path)

        full_text = "\n".join(
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ).strip()

        if full_text:

            pages.append({
                "page": None,
                "text": full_text
            })

    if not pages:
        raise ValueError(
            "No readable text was found in this document. "
            "It may be an image-only PDF or an empty document."
        )

    return pages
