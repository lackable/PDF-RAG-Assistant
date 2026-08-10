"""Safely remove one PDF from the docstore, Chroma, and BM25 index."""

from __future__ import annotations

import argparse
import logging

from pipeline import bm25_store, chroma_store, corpus_manifest, docstore


logger = logging.getLogger("delete_pdf")


def delete_pdf(pdf_stem: str) -> bool:
    if not docstore.pdf_exists(pdf_stem):
        logger.warning("%s is not present in the docstore", pdf_stem)
        return False

    corpus_manifest.write("updating", operation="delete", pdf_stem=pdf_stem)
    try:
        # Delete vectors first but do not suppress failures: a failed delete must
        # not be reported as a successful cross-store operation.
        chroma_store.delete_by_pdf(pdf_stem)
        docstore.delete_pdf(pdf_stem)
        bm25_store.build_index()
        store = docstore._load_store()
        corpus_manifest.write(
            "ready",
            operation="delete",
            pdf_stem=pdf_stem,
            document_count=len(store.get("pdfs", {})),
            chunk_count=len(store.get("chunks", [])),
        )
    except Exception as exc:
        corpus_manifest.write(
            "failed",
            operation="delete",
            pdf_stem=pdf_stem,
            error=type(exc).__name__,
        )
        logger.exception("Failed to delete %s consistently", pdf_stem)
        return False

    logger.info("Deleted %s from all stores", pdf_stem)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_stem", help="Exact document stem shown in the docstore")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm deletion without an interactive prompt",
    )
    args = parser.parse_args()

    if not args.yes:
        confirmation = input(f"Delete '{args.pdf_stem}' from all stores? [y/N] ")
        if confirmation.strip().lower() not in {"y", "yes"}:
            logger.info("Deletion cancelled")
            return 1
    return 0 if delete_pdf(args.pdf_stem) else 1


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
    )
    raise SystemExit(main())
