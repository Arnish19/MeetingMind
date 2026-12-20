"""Embed stored transcript chunks again with the configured provider.

    python -m app.cli.reembed           # report only
    python -m app.cli.reembed --apply

Only rows whose ``embedding_model`` is the configured model are touched: vectors from another model need a
different procedure. Back up the column first (05-devops/IMPROVEMENTS.md, "Moving stored vectors").
"""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.models.meeting import TranscriptChunk
from app.services.embedding import EmbeddingService
from app.services.embedding_deps import get_embedding_service

BATCH = 50


async def reembed(session: AsyncSession, service: EmbeddingService, model: str, apply: bool) -> dict[str, int]:
    """Returns the number of chunks per stored model; rows of ``model`` are rewritten when ``apply`` is set."""
    counted = await session.execute(select(TranscriptChunk.embedding_model, func.count()).group_by(TranscriptChunk.embedding_model))
    counts = {name: count for name, count in counted.all()}
    if not apply:
        return counts
    ids = list((await session.execute(select(TranscriptChunk.id).where(TranscriptChunk.embedding_model == model))).scalars())
    for start in range(0, len(ids), BATCH):
        rows = list((await session.execute(select(TranscriptChunk).where(TranscriptChunk.id.in_(ids[start : start + BATCH])))).scalars())
        for row, vector in zip(rows, await service.embed_texts([row.text for row in rows]), strict=True):
            row.embedding = vector
        await session.commit()
    return counts


async def main(apply: bool) -> None:
    settings = get_settings()
    async with AsyncSessionLocal() as session:
        counts = await reembed(session, get_embedding_service(settings), settings.embedding_model, apply)
    for name, count in sorted(counts.items()):
        if name != settings.embedding_model:
            print(f"{count} chunks of {name}: left alone")
        else:
            print(f"{count} chunks of {name}: {'re-embedded' if apply else 'would be re-embedded (--apply)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    asyncio.run(main(parser.parse_args().apply))
