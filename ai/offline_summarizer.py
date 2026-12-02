"""
ai/offline_summarizer.py — Basic rule-based summary used when Qwen is unavailable.
"""
import re


def _split_sentences(text: str) -> list[str]:
    """Split extracted text into useful sentences without changing its wording."""
    text = re.sub(r"\s+", " ", text or "").strip()

    parts = re.split(r"(?<=[.!?।])\s+", text)

    return [
        part.strip()
        for part in parts
        if len(part.strip()) >= 20
    ]


def _detect_document_type(text: str) -> str:
    """Identify a likely document type using visible keywords only."""
    value = text.lower()

    # Order matters: specific types come before the generic "agreement".
    patterns = [
        (("summons", "court appearance"), "Court Summons"),
        (("legal notice", "notice is hereby"), "Legal Notice"),
        (("rent agreement", "rental agreement"), "Rent Agreement"),
        (("loan agreement", "loan account"), "Loan Document"),
        (("sale deed", "deed of sale"), "Sale Deed"),
        (("affidavit", "sworn statement"), "Affidavit"),
        (("order of the court", "court order"), "Court Order"),
        (("invoice", "tax invoice"), "Invoice"),
        (("agreement", "hereinafter"), "Agreement"),
    ]

    for keywords, label in patterns:
        if any(keyword in value for keyword in keywords):
            return label

    return "Document (type not identified)"


def generate_offline_summary(text: str) -> dict:
    """
    Create a basic extractive summary.
    It does not use an AI model and does not invent legal advice.
    """
    sentences = _split_sentences(text)

    if not sentences:
        raise ValueError("Not enough readable text to create an offline summary.")

    important_keywords = (
        "notice", "court", "hearing", "date", "payment",
        "amount", "due", "pay", "rent", "agreement",
        "respond", "reply", "submit", "deadline",
        "summons", "order", "penalty", "कानूनी",
        "न्यायालय", "तारीख", "राशि", "भुगतान",
    )

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (
            sum(word in item[1].lower() for word in important_keywords),
            -item[0],
        ),
        reverse=True,
    )

    selected = []
    for _, sentence in ranked:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) == 4:
            break

    # Preserve the document's own wording.
    key_details = " ".join(selected)

    first_sentence = sentences[0]

    date_pattern = (
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|\d{4}-\d{2}-\d{2})\b"
    )
    dates = list(dict.fromkeys(re.findall(date_pattern, text)))[:10]

    return {
        "document_type": _detect_document_type(text),
        "summary": {
            "what_it_is": first_sentence,
            "what_it_means": (
                "The following important statements were found "
                "in the document: " + key_details
            ),
            "what_to_do": (
                "Review the dates, amounts and instructions written "
                "in the original document. If this is a legal notice "
                "or court document, consider consulting a qualified "
                "lawyer before taking action."
            ),
        },
        "extracted_dates": dates,
        "extracted_amounts": [],
        "summary_mode": "offline",
        "audio_filename": None,
        "chatbot_available": False,
        "translation_available": False,
    }