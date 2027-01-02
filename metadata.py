"""Company metadata for the PixelVsParse corpus.

The company filter needs the company known upfront. This module puts the
company identity inside the system instead: every PDF gets its company,
year, quarter and document type from its file name, and a question can be
matched to a company by the names people actually write (American Express,
AMEX, JnJ, J&J, MGM, Ulta Beauty...).

Measured on data/questions.json: 59 of 60 questions name their company in a
form the aliases catch, 0 match the wrong company, 1 names no company at
all and must search the whole corpus.
"""

import json
import re
from pathlib import Path

from methods.common import company_of

ALIASES = {
    "AES": ["aes"],
    "AMCOR": ["amcor"],
    "AMD": ["amd"],
    "AMERICANEXPRESS": ["american express", "amex"],
    "BESTBUY": ["best buy"],
    "BOEING": ["boeing"],
    "JOHNSON_JOHNSON": ["johnson & johnson", "johnson and johnson", "jnj", "j&j"],
    "MGMRESORTS": ["mgm resorts", "mgm"],
    "ULTABEAUTY": ["ulta beauty", "ulta"],
    "VERIZON": ["verizon"],
}


def company_from_question(question: str) -> str | None:
    """The company a question is about, or None if it names none."""
    text = question.lower()
    for company, names in ALIASES.items():
        for name in names:
             if re.search(rf"\b{re.escape(name)}\b", text):
                return company
    return None


def docs_for_question(question: str) -> list[str] | None:
    """PDFs to search for a question, from its company metadata.

    Returns the company's PDFs when the question names a company, else
    None, meaning search the whole corpus. In a real product this is
    where you would ask the user which company they mean; in this
    benchmark there is nobody to ask, so it falls back to open search.
    """
    from methods.common import DOCS, company_docs

    company = company_from_question(question)
    if company is None:
        return None
    for doc in DOCS:
        if company_of(doc) == company:
            return company_docs(doc)
    return None


def build_metadata() -> dict:
    """Company, year, quarter and document type for every corpus PDF."""
    sources = json.loads(Path("data/pdf_sources.json").read_text())
    metadata = {}
    for s in sources:
        name = s["file"]
        year = re.search(r"_(20\d\d)", name).group(1)
        m = re.search(r"_20\d\d(Q\d)?_(.+)\.pdf$", name)
        metadata[name] = {
            "company": company_of(name),
            "year": year,
            "quarter": m.group(1),
            "doc_type": m.group(2),
            "pages": s["pages"],
        }
    Path("data/company_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    metadata = build_metadata()
    print(len(metadata))
    for name, m in metadata.items():
        print(name, m["company"], m["year"], m["doc_type"])
