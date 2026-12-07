import pytest

from backend.core.config import MAX_FILE_SIZE_BYTES
from backend.services.resume_parser import (
    FileParsingError,
    FileValidationError,
    parse_resume_file,
)
from tests.conftest import build_doc_bytes, build_docx_bytes, build_minimal_pdf_bytes


def test_parse_valid_pdf_with_unicode_accents():
    try:
        from weasyprint import HTML
        pdf = HTML(
            string=(
                "<html><body>"
                "<p>Jane Doe</p>"
                "<p>jane@example.com</p>"
                "<p>Senior Python Developer résumé &amp; ﬁnancial systems</p>"
                "<p>Experience with FastAPI and PostgreSQL</p>"
                "</body></html>"
            )
        ).write_pdf()
        has_utf8_pdf = True
    except Exception:
        pdf = build_minimal_pdf_bytes(
            "Jane Doe\njane@example.com\nSenior Python Developer\nExperience with FastAPI and PostgreSQL"
        )
        has_utf8_pdf = False

    text, meta = parse_resume_file(pdf, 'resume.pdf')
    assert meta['file_type'] == 'pdf'
    assert meta['success'] is True
    assert 'Jane Doe' in text
    assert 'PostgreSQL' in text
    if has_utf8_pdf:
        assert 'résumé' in text
        assert 'financial' in text


def test_parse_valid_docx():
    docx_bytes = build_docx_bytes(
        paragraphs=[
            "John Smith",
            "john@example.com | +1-555-0100",
            "EXPERIENCE",
            "Backend Engineer at Acme Corp — Developed ﬁnancial FastAPI microservices handling 10k requests/day",
        ],
        table_rows=[["Skills", "Python, FastAPI, Docker, PostgreSQL"]],
    )
    text, meta = parse_resume_file(docx_bytes, 'resume.docx')
    assert meta['file_type'] == 'docx'
    assert 'John Smith' in text
    assert 'financial' in text  # NFKC normalized ligature ﬁ -> fi
    assert 'PostgreSQL' in text


def test_parse_valid_doc():
    doc_bytes = build_doc_bytes([
        "Alice Johnson",
        "alice@example.com",
        "Software Engineer with 5 years of Python, Django, and AWS experience.",
    ])
    if doc_bytes is None:
        pytest.skip('No .doc converter available in test environment')
    text, meta = parse_resume_file(doc_bytes, 'resume.doc')
    assert meta['file_type'] == 'doc'
    assert 'Alice Johnson' in text
    assert 'Django' in text


def test_empty_file_rejected():
    with pytest.raises(FileValidationError):
        parse_resume_file(b'', 'empty.pdf')


def test_corrupted_pdf_and_docx_rejected():
    with pytest.raises(FileParsingError):
        parse_resume_file(b'%PDF-1.4\ncorrupted binary garbage\x00\xff\xfe', 'broken.pdf')

    with pytest.raises(FileValidationError):
        parse_resume_file(b'PK\x03\x04corrupted zip bytes', 'broken.docx')


def test_scanned_pdf_and_whitespace_only_pdf_rejected():
    scanned_pdf = build_minimal_pdf_bytes("")
    with pytest.raises(FileParsingError):
        parse_resume_file(scanned_pdf, 'scanned.pdf')

    tiny_pdf = build_minimal_pdf_bytes("   1   ")
    with pytest.raises(FileParsingError):
        parse_resume_file(tiny_pdf, 'blank.pdf')


def test_large_file_over_5mb_rejected():
    oversized = b'%PDF-1.4\n' + (b'A' * (MAX_FILE_SIZE_BYTES + 1024))
    with pytest.raises(FileValidationError) as exc:
        parse_resume_file(oversized, 'huge.pdf')
    assert 'exceeds' in str(exc.value).lower()


def test_unsupported_extension_and_mismatched_mime_rejected():
    with pytest.raises(FileValidationError):
        parse_resume_file(b'Plain text resume content here for testing.', 'resume.txt')

    # PNG magic bytes masquerading as .pdf
    fake_png_pdf = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + b'\x00' * 100
    with pytest.raises(FileValidationError):
        parse_resume_file(fake_png_pdf, 'fake.pdf')

    # Real DOCX bytes renamed to .pdf
    docx_bytes = build_docx_bytes(["Valid docx text masquerading as pdf for security testing."])
    with pytest.raises(FileValidationError):
        parse_resume_file(docx_bytes, 'wrong_ext.pdf')
