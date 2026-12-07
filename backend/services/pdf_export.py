import logging

try:
    from weasyprint import HTML
    WEASYPRINT_INSTALLED = True
except (ImportError, OSError):
    HTML = None
    WEASYPRINT_INSTALLED = False

logger = logging.getLogger('ats_resume_scorer')


def generate_combined_pdf(html_docs: dict[str, str]) -> bytes:
    if not WEASYPRINT_INSTALLED or HTML is None:
        raise ImportError(
            "WeasyPrint or its system libraries (pango/cairo/gobject) are not available. "
            "PDF generation is unavailable."
        )
    if not html_docs:
        raise ValueError("No HTML report sections provided for PDF generation.")

    documents = [HTML(string=html_str).render() for html_str in html_docs.values()]

    first_doc = documents[0]
    for other_doc in documents[1:]:
        for page in other_doc.pages:
            first_doc.pages.append(page)

    return first_doc.write_pdf()
