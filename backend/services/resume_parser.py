import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple
import unicodedata
import zipfile

from docx import Document
import pdfplumber
import PyPDF2

try:
    import magic as _magic
    _MAGIC_AVAILABLE = True
except (ImportError, OSError):
    _magic = None
    _MAGIC_AVAILABLE = False

from backend.core.config import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIME_TYPES,
)
from backend.utils.file_utils import (
    ATSBaseError,
    FileParsingError,
    TextExtractionError,
    log_error,
    log_info,
    log_warning,
    with_fallback,
)


class FileValidationError(ATSBaseError):
    pass


_MIN_MEANINGFUL_ALNUM_CHARS = 20


def _clean_extracted_text(text: str) -> str:
    """Normalize Unicode ligatures, remove null/control chars, and tidy whitespace."""
    if not text:
        return ''
    normalized = unicodedata.normalize('NFKC', text)
    normalized = normalized.replace('\x00', '').replace('\r\n', '\n').replace('\r', '\n')
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in normalized.split('\n')]
    # Collapse runs of >2 blank lines
    cleaned_lines = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 2:
                cleaned_lines.append('')
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return '\n'.join(cleaned_lines).strip()


def _has_meaningful_text(text: str) -> bool:
    alnum_count = sum(1 for ch in text if ch.isalnum())
    return alnum_count >= _MIN_MEANINGFUL_ALNUM_CHARS


def _is_docx_zip(file_data: bytes) -> bool:
    if not file_data.startswith(b'PK\x03\x04'):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(file_data)) as zf:
            names = set(zf.namelist())
            return 'word/document.xml' in names and '[Content_Types].xml' in names
    except Exception:
        return False


def _detect_mime_type(file_data: bytes) -> str:
    """Detect file MIME type using libmagic, magic bytes, ZIP inspection, or `file` CLI."""
    # Check unambiguous binary signatures first
    if file_data.lstrip().startswith(b'%PDF-'):
        return 'application/pdf'

    if _is_docx_zip(file_data):
        return 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'

    if _MAGIC_AVAILABLE and _magic is not None:
        try:
            detected = _magic.from_buffer(file_data, mime=True)
            if detected == 'application/zip' and _is_docx_zip(file_data):
                return 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            if detected and detected != 'application/octet-stream':
                return detected
        except Exception:
            pass

    # Fallback: OLE2 Compound File header used by legacy .doc
    if file_data.startswith(b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'):
        # Verify via `/usr/bin/file` if available to distinguish .doc from .xls/.ppt
        file_bin = shutil.which('file')
        if file_bin:
            try:
                proc = subprocess.run(
                    [file_bin, '-b', '--mime-type', '-'],
                    input=file_data[:65536],
                    capture_output=True,
                    timeout=5,
                )
                cli_mime = proc.stdout.decode('utf-8', errors='ignore').strip()
                if cli_mime:
                    return cli_mime
            except Exception:
                pass
        return 'application/msword'

    file_bin = shutil.which('file')
    if file_bin:
        try:
            proc = subprocess.run(
                [file_bin, '-b', '--mime-type', '-'],
                input=file_data[:65536],
                capture_output=True,
                timeout=5,
            )
            cli_mime = proc.stdout.decode('utf-8', errors='ignore').strip()
            if cli_mime:
                return cli_mime
        except Exception:
            pass

    return 'application/octet-stream'


def validate_file(file_data: bytes, filename: str) -> Tuple[bool, str, Optional[str]]:
    if not file_data:
        return False, 'Uploaded file is empty. Please check the file and try again.', None

    file_size_bytes = len(file_data)
    if file_size_bytes > MAX_FILE_SIZE_BYTES:
        size_mb = file_size_bytes / (1024 * 1024)
        return False, (
            f'File size ({size_mb:.2f} MB) exceeds the maximum of {MAX_FILE_SIZE_MB} MB. '
            'Please upload a smaller file or compress your resume.'
        ), None

    ext = Path(filename or '').suffix.lower()
    if ext and ext not in SUPPORTED_EXTENSIONS:
        supported_ext = ', '.join(sorted(SUPPORTED_EXTENSIONS))
        return False, (
            f"Unsupported file extension '{ext}'. Please upload one of: {supported_ext}."
        ), None

    try:
        mime_type = _detect_mime_type(file_data)
    except Exception as e:
        return False, f'Error determining the file type: {e}', None

    if mime_type not in SUPPORTED_MIME_TYPES:
        return False, (
            f'Unsupported file type: {mime_type}. '
            'Please upload a valid PDF, DOC, or DOCX file.'
        ), None

    detected_short = SUPPORTED_MIME_TYPES[mime_type]
    if ext and ext.lstrip('.') != detected_short:
        # Allow .doc only if its real type is doc (not pdf/png disguised as .doc)
        return False, (
            f"File extension '{ext}' does not match detected file contents ({mime_type}). "
            'Please upload an unmodified PDF, DOC, or DOCX resume.'
        ), None

    return True, '', detected_short


def _extract_pdf_hyperlinks(file_data: bytes) -> str:
    urls = []
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_data))
        for page in reader.pages:
            if '/Annots' not in page:
                continue
            for annot_ref in page['/Annots']:
                try:
                    annot = annot_ref.get_object()
                    if annot.get('/Subtype') != '/Link':
                        continue
                    action = annot.get('/A', {})
                    uri = action.get('/URI', '')
                    if uri and isinstance(uri, (str, bytes)):
                        if isinstance(uri, bytes):
                            uri = uri.decode('utf-8', errors='ignore')
                        uri = uri.strip()
                        if uri.startswith(('http://', 'https://')) and uri not in urls:
                            urls.append(uri)
                except Exception:
                    pass
    except Exception:
        pass
    return '\n'.join(urls)


def _extract_pdf_with_pdfplumber(file_data: bytes) -> str:
    pages_text = []
    with pdfplumber.open(io.BytesIO(file_data)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)

    text = _clean_extracted_text('\n'.join(pages_text))
    if not _has_meaningful_text(text):
        raise TextExtractionError(
            'pdfplumber extracted insufficient text',
            user_message='No selectable text could be extracted from the PDF.',
        )

    hyperlinks = _extract_pdf_hyperlinks(file_data)
    if hyperlinks:
        text = text + '\n' + hyperlinks

    return text.strip()


def _extract_pdf_with_pypdf2(file_data: bytes) -> str:
    pages_text = []
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_data))
    if getattr(pdf_reader, 'is_encrypted', False):
        raise TextExtractionError(
            'PDF is encrypted',
            user_message='Password-protected PDFs are not supported.',
        )
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages_text.append(page_text)

    text = _clean_extracted_text('\n'.join(pages_text))
    if not _has_meaningful_text(text):
        raise TextExtractionError(
            'PyPDF2 extracted insufficient text',
            user_message='No selectable text could be extracted from the PDF.',
        )

    hyperlinks = _extract_pdf_hyperlinks(file_data)
    if hyperlinks:
        text = text + '\n' + hyperlinks

    return text.strip()


def extract_text_from_pdf(file_data: bytes) -> str:
    try:
        result, used_fallback = with_fallback(
            _extract_pdf_with_pdfplumber,
            _extract_pdf_with_pypdf2,
            file_data,
            log_fallback=True,
        )
        if used_fallback:
            log_info('PDF extraction succeeded using PyPDF2 fallback', context='resume_parser')
        return result
    except Exception as e:
        log_error(e, context='extract_text_from_pdf')
        raise FileParsingError(
            'Failed to extract text from PDF. The PDF may be corrupted, '
            'password-protected, empty, or contain only scanned images. '
            'Please ensure it contains selectable text.'
        ) from e


def extract_text_from_docx(file_data: bytes) -> str:
    try:
        doc = Document(io.BytesIO(file_data))
        text_parts = []
        seen_headers = set()

        for section in doc.sections:
            for p in section.header.paragraphs:
                val = p.text.strip()
                if val and val not in seen_headers:
                    seen_headers.add(val)
                    text_parts.append(val)

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)

        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    text_parts.append(' | '.join(dict.fromkeys(row_cells)))

        text = _clean_extracted_text('\n'.join(text_parts))

        if not _has_meaningful_text(text):
            raise FileParsingError(
                'No meaningful text could be extracted from the DOCX document. '
                'The document may be empty or contain only images.'
            )

        try:
            seen_urls = set()
            for rel in doc.part.rels.values():
                if 'hyperlink' in rel.reltype.lower():
                    url = getattr(rel, '_target', '')
                    if isinstance(url, str) and url.startswith(('http://', 'https://')) and url not in seen_urls:
                        seen_urls.add(url)
                        text += '\n' + url
        except Exception:
            pass

        log_info(f'Extracted {len(text)} chars from DOCX', context='resume_parser')
        return text.strip()

    except FileParsingError:
        raise
    except Exception as e:
        log_error(e, context='extract_text_from_docx')
        raise FileParsingError(
            'Failed to extract text from DOCX. '
            'The document may be corrupted or in an unsupported format.'
        ) from e


def extract_text_from_doc(file_data: bytes) -> str:
    """Extract text from legacy binary .doc files using macOS textutil or soffice/antiword."""
    textutil_bin = shutil.which('textutil') or ('/usr/bin/textutil' if os.path.exists('/usr/bin/textutil') else None)
    antiword_bin = shutil.which('antiword')
    soffice_bin = shutil.which('soffice') or shutil.which('libreoffice')

    extracted = ''
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = os.path.join(tmpdir, 'resume.doc')
            with open(doc_path, 'wb') as f:
                f.write(file_data)

            if textutil_bin:
                proc = subprocess.run(
                    [textutil_bin, '-convert', 'txt', '-stdout', doc_path],
                    capture_output=True,
                    timeout=15,
                )
                if proc.returncode == 0:
                    extracted = proc.stdout.decode('utf-8', errors='replace')
            elif antiword_bin:
                proc = subprocess.run(
                    [antiword_bin, doc_path],
                    capture_output=True,
                    timeout=15,
                )
                if proc.returncode == 0:
                    extracted = proc.stdout.decode('utf-8', errors='replace')
            elif soffice_bin:
                proc = subprocess.run(
                    [soffice_bin, '--headless', '--convert-to', 'txt:Text', '--outdir', tmpdir, doc_path],
                    capture_output=True,
                    timeout=30,
                )
                txt_path = os.path.join(tmpdir, 'resume.txt')
                if proc.returncode == 0 and os.path.exists(txt_path):
                    with open(txt_path, 'r', encoding='utf-8', errors='replace') as tf:
                        extracted = tf.read()
            else:
                raise FileParsingError(
                    'No legacy .doc converter (textutil/antiword/libreoffice) is available on this system. '
                    'Please convert your .doc file to .docx or .pdf and try again.'
                )
    except FileParsingError:
        raise
    except Exception as e:
        log_error(e, context='extract_text_from_doc')
        raise FileParsingError(
            'Failed to extract text from .doc file. The file may be corrupted or encrypted.'
        ) from e

    cleaned = _clean_extracted_text(extracted)
    if not _has_meaningful_text(cleaned):
        raise FileParsingError(
            'No meaningful text could be extracted from the .doc file. '
            'The document may be empty, corrupted, or password-protected.'
        )

    log_info(f'Extracted {len(cleaned)} chars from DOC', context='resume_parser')
    return cleaned


def extract_text(file_data: bytes, file_type: str) -> str:
    if file_type == 'pdf':
        return extract_text_from_pdf(file_data)
    if file_type == 'docx':
        return extract_text_from_docx(file_data)
    if file_type == 'doc':
        return extract_text_from_doc(file_data)
    raise FileValidationError(
        f'Invalid file type: {file_type}. Supported types are: pdf, doc, and docx.'
    )


def parse_resume_file(file_data: bytes, filename: str) -> Tuple[str, dict]:
    log_info(f'Parsing file: {filename}', context='parse_resume_file')

    try:
        is_valid, error_msg, file_type = validate_file(file_data, filename)
        if not is_valid or not file_type:
            log_warning(f'Validation failed for file {filename}: {error_msg}', context='parse_resume_file')
            raise FileValidationError(error_msg)
    except FileValidationError:
        raise
    except Exception as e:
        log_error(e, context='parse_resume_file_validation')
        raise FileValidationError(
            'Could not validate the uploaded file. Please ensure it is a valid PDF, DOC, or DOCX.'
        ) from e

    try:
        text = extract_text(file_data, file_type)
        log_info(f'Extracted {len(text)} chars from {filename}', context='parse_resume_file')
    except FileParsingError:
        raise
    except Exception as e:
        log_error(e, context='parse_resume_file_extraction')
        raise FileParsingError(
            'An unexpected error occurred while processing the file. Please try again.'
        ) from e

    metadata = {
        'filename': filename,
        'file_type': file_type,
        'file_size_bytes': len(file_data),
        'text_length': len(text),
        'success': True,
    }
    return text, metadata
