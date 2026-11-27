
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class ContextualChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    block_ids: list[str]


class ContextualChunker:

    def __init__(
        self,
        target_chars: int = 1800,
        max_chars: int = 3000,
    ):
        if not 0 < target_chars <= max_chars:
            raise ValueError("Tailles de chunks invalides")

        self.target_chars = target_chars
        self.max_chars = max_chars

    def chunk_document(
        self,
        document: dict,
    ) -> list[ContextualChunk]:

        chunks = []
        document_id = document["document_id"]

        for page in document["pages"]:
            page_number = page["page_number"]

            current_texts = []
            current_block_ids = []
            current_length = 0
            chunk_index = 0

            def flush():
                nonlocal chunk_index, current_length

                if not current_texts:
                    return

                chunk_index += 1

                chunks.append(
                    ContextualChunk(
                        chunk_id=(
                            f"{document_id}"
                            f"-p{page_number}"
                            f"-c{chunk_index}"
                        ),
                        document_id=document_id,
                        filename=document["filename"],
                        page_number=page_number,
                        text="\n".join(current_texts),
                        block_ids=current_block_ids.copy(),
                    )
                )

                current_texts.clear()
                current_block_ids.clear()
                current_length = 0

            for block in page["blocks"]:
                text = block["text"].strip()

                if not text:
                    continue

                if (
                    current_texts
                    and current_length + len(text)
                    > self.target_chars
                ):
                    flush()

                # Les blocs exceptionnellement longs
                # restent intacts pour préserver les
                # références et les citations exactes.
                current_texts.append(text)
                current_block_ids.append(
                    block["block_id"]
                )
                current_length += len(text)

            flush()

        return chunks


def load_chunks(
    documents_dir: str | Path,
) -> list[ContextualChunk]:

    chunker = ContextualChunker()
    chunks = []

    for path in sorted(
        Path(documents_dir).glob("*.json")
    ):
        document = json.loads(
            path.read_text(encoding="utf-8")
        )

        chunks.extend(
            chunker.chunk_document(document)
        )

    return chunks
