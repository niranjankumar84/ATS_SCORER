from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from docx import Document
import jwt
import pytest
from sentence_transformers import SentenceTransformer
import spacy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import SENTENCE_TRANSFORMER_MODEL, SPACY_MODEL_PRIMARY


def build_minimal_pdf_bytes(text: str = "") -> bytes:
    """Create a valid PDF in pure Python (using text stream if non-empty, or blank page)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    if escaped.strip():
        lines = escaped.splitlines()
        text_ops = ["BT", "/F1 12 Tf", "50 750 Td", "14 TL"]
        for i, line in enumerate(lines):
            if i == 0:
                text_ops.append(f"({line}) Tj")
            else:
                text_ops.append(f"T* ({line}) Tj")
        text_ops.append("ET")
        stream_content = "\n".join(text_ops).encode("latin-1", errors="replace")
    else:
        stream_content = b""

    objs = []
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objs.append(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    )
    objs.append(
        f"4 0 obj\n<< /Length {len(stream_content)} >>\nstream\n".encode("ascii")
        + stream_content
        + b"\nendstream\nendobj\n"
    )
    objs.append(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(out.tell())
        out.write(obj)

    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()


def build_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.rows[r_idx].cells[c_idx].text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def build_doc_bytes(paragraphs: list[str]) -> bytes | None:
    textutil = shutil.which("textutil") or ("/usr/bin/textutil" if os.path.exists("/usr/bin/textutil") else None)
    if not textutil:
        return None
    docx_bytes = build_docx_bytes(paragraphs)
    with tempfile.TemporaryDirectory() as d:
        docx_p = os.path.join(d, "in.docx")
        doc_p = os.path.join(d, "out.doc")
        with open(docx_p, "wb") as f:
            f.write(docx_bytes)
        proc = subprocess.run(
            [textutil, "-convert", "doc", docx_p, "-output", doc_p],
            capture_output=True,
        )
        if proc.returncode != 0 or not os.path.exists(doc_p):
            return None
        with open(doc_p, "rb") as f:
            return f.read()


@pytest.fixture(scope="session")
def loaded_nlp():
    try:
        return spacy.load(SPACY_MODEL_PRIMARY)
    except OSError:
        return spacy.load("en_core_web_sm")


@pytest.fixture(scope="session")
def loaded_embedder():
    return SentenceTransformer(SENTENCE_TRANSFORMER_MODEL, local_files_only=True)


@pytest.fixture(scope="session")
def ec_keypair():
    priv = ec.generate_private_key(ec.SECP256R1())
    pub = priv.public_key()
    return priv, pub


@pytest.fixture(scope="session")
def rsa_keypair():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = priv.public_key()
    return priv, pub


def make_jwt(
    key,
    alg: str,
    sub: str = "11111111-1111-1111-1111-111111111111",
    aud: str = "authenticated",
    iss: str | None = None,
    exp_delta_seconds: int = 3600,
    kid: str = "test-kid-1",
    omit_sub: bool = False,
    omit_exp: bool = False,
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict = {"aud": aud, "iat": int(now.timestamp())}
    if not omit_sub:
        payload["sub"] = sub
    if not omit_exp:
        payload["exp"] = int((now + timedelta(seconds=exp_delta_seconds)).timestamp())
    if iss is not None:
        payload["iss"] = iss
    headers = {"kid": kid} if alg in ("ES256", "RS256") else {}
    return jwt.encode(payload, key, algorithm=alg, headers=headers)
