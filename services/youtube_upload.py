"""
YouTube Upload

Uploading a local video to one of the owner's channels with what the owner
chose in its YouTube tab: title, description, thumbnail, who sees it and when,
playlist, whether it is for kids, language, category and tags. What a new
upload starts with is each channel's upload defaults (Settings > YouTube);
until the owner saves them, they are suggested from the channel's newest upload.

An upload is a task of the queue, run by the worker (run): the file goes in
chunks of a resumable upload, each one recorded in youtube_uploads. A queued
upload is cancelled at once; a running one is 'stopping' until the worker stops
it between chunks, and holds
its video meanwhile. Once YouTube has the video it is linked to the local video
(also when the cancellation came with the last chunk: it is uploaded) and only
then the thumbnail and the playlist follow: if one of those fails the upload
ends in error saying so, and the video stays linked. The worker never runs an
upload twice: a retry could leave two copies on the channel.
"""

import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from typing import Literal

import aiosqlite
from googleapiclient.http import MediaFileUpload
from pydantic import BaseModel, ConfigDict

from i18n.i18n import translate as t
from services import youtube_publish
from services.directory_service import DirectoryService
from services.youtube_service import (
    ACTIVE_UPLOAD_SQL,
    ChannelNotFound,
    YouTubeError,
    channel_credentials,
    client,
    execute,
    in_thread,
)

logger = logging.getLogger(__name__)

PRIVACIES = ("private", "unlisted", "public")
# A cancellation stops these; once YouTube has the video it is too late
CANCELLABLE = ("pending", "uploading")
# Size of each piece of the resumable upload (a multiple of 256 KiB)
CHUNK_BYTES = 16 * 1024 * 1024
# Retries of one chunk on errors Google says are temporary (5xx, dropped connection)
CHUNK_RETRIES = 3
# Give an in-flight final response a chance to return its ID during shutdown.
FINAL_RESPONSE_GRACE_SECONDS = 15
PAGE_SIZE = 50
# Newest uploads (as last read) asked for to suggest defaults: one deleted since is skipped
SUGGESTION_CANDIDATES = 5

INTERRUPTED_MESSAGE = "Upload interrupted before the final chunk reached YouTube"
UNCERTAIN_MESSAGE = "The final upload response is missing. Check the channel in YouTube Studio before uploading again."
INTERRUPTED_AFTER_MESSAGE = (
    "Upload interrupted after YouTube got the video: it is linked, but its thumbnail, visibility or playlist may still need attention"
)
# An interrupted final chunk must be checked even if cancellation was requested.
INTERRUPTED_SQL = (
    "UPDATE youtube_uploads SET status = CASE WHEN status = 'stopping' AND NOT final_chunk_pending "
    "THEN 'cancelled' ELSE 'error' END, "
    "error_message = CASE WHEN final_chunk_pending THEN ? WHEN status = 'stopping' THEN NULL "
    "WHEN youtube_video_id IS NULL THEN ? ELSE ? END, "
    "updated_at = CURRENT_TIMESTAMP WHERE status IN ('uploading', 'stopping', 'processing')"
)


INTERRUPTED_MESSAGES = (UNCERTAIN_MESSAGE, INTERRUPTED_MESSAGE, INTERRUPTED_AFTER_MESSAGE)


class UploadDefaults(BaseModel):
    """What a channel's new uploads start with."""
    model_config = ConfigDict(extra="forbid")

    privacy: Literal["private", "unlisted", "public"]
    playlist_id: str | None
    language: str | None  # i18nLanguages hl, e.g. "es"
    made_for_kids: bool
    category_id: str | None
    tags: list[str]


# What a channel with nothing saved or to suggest from starts with
BASE_DEFAULTS = UploadDefaults(
    privacy="private", playlist_id=None, language=None, made_for_kids=False, category_id=None, tags=[],
)


class UploadRefused(ValueError):
    """The upload cannot start as asked; says why, in the owner's language."""


class UploadNotFound(LookupError):
    """No video or upload with that id."""


async def options(db: aiosqlite.Connection, channel_id: str, region: str, language: str) -> dict:
    """What the upload form of a channel offers: its playlists, YouTube's categories
    (of the region) and languages (named in the language), and its upload defaults."""
    credentials = await channel_credentials(db, channel_id)
    categories = await execute(credentials, lambda youtube: youtube.videoCategories().list(
        part="snippet", regionCode=region, hl=language,
    ))
    languages = await execute(credentials, lambda youtube: youtube.i18nLanguages().list(part="snippet", hl=language))
    playlists, page = [], None
    while True:
        answer = await execute(credentials, lambda youtube, page=page: youtube.playlists().list(
            part="snippet", mine=True, maxResults=PAGE_SIZE, pageToken=page,
        ))
        playlists += [{"id": item["id"], "title": item["snippet"]["title"]} for item in answer.get("items", [])]
        page = answer.get("nextPageToken")
        if not page:
            break
    categories = [
        {"id": item["id"], "title": item["snippet"]["title"]}
        for item in categories.get("items", []) if item["snippet"].get("assignable")
    ]
    languages = sorted(
        ({"id": item["snippet"]["hl"], "name": item["snippet"]["name"]} for item in languages.get("items", [])),
        key=lambda item: item["name"].casefold(),
    )
    defaults, suggested = await _saved_defaults(db, channel_id), False
    if defaults is None:
        defaults = await _suggested_defaults(db, credentials, channel_id)
        suggested = defaults is not None
    defaults = _within(defaults or BASE_DEFAULTS, playlists, categories, languages)
    return {
        "categories": categories,
        "languages": languages,
        "playlists": playlists,
        "defaults": defaults.model_dump(),
        "suggested": suggested,
    }


def _within(defaults: UploadDefaults, playlists: list, categories: list, languages: list) -> UploadDefaults:
    """The defaults as the form can show and send them: a playlist, category or
    language the channel or YouTube no longer offers is left out, and a language
    with a region YouTube does not list (es-ES) becomes its language (es)."""
    codes = {language["id"] for language in languages}
    language = defaults.language
    if language not in codes:
        base = language.split("-")[0] if language else None
        language = base if base in codes else None
    return defaults.model_copy(update={
        "playlist_id": defaults.playlist_id if defaults.playlist_id in {item["id"] for item in playlists} else None,
        "category_id": defaults.category_id if defaults.category_id in {item["id"] for item in categories} else None,
        "language": language,
    })


async def save_defaults(db: aiosqlite.Connection, channel_id: str, defaults: UploadDefaults) -> None:
    cursor = await db.execute(
        "UPDATE youtube_channels SET upload_defaults = ? WHERE channel_id = ?",
        (defaults.model_dump_json(), channel_id),
    )
    await db.commit()
    if cursor.rowcount == 0:
        raise ChannelNotFound(channel_id)


async def _saved_defaults(db: aiosqlite.Connection, channel_id: str) -> UploadDefaults | None:
    async with db.execute("SELECT upload_defaults FROM youtube_channels WHERE channel_id = ?", (channel_id,)) as cursor:
        row = await cursor.fetchone()
    return UploadDefaults.model_validate_json(row[0]) if row and row[0] else None


async def _suggested_defaults(db: aiosqlite.Connection, credentials, channel_id: str) -> UploadDefaults | None:
    """What the channel's newest upload has; None when it has none (as last read,
    or they were all deleted since)."""
    async with db.execute(
        "SELECT youtube_video_id FROM youtube_videos WHERE channel_id = ? ORDER BY published_at DESC LIMIT ?",
        (channel_id, SUGGESTION_CANDIDATES),
    ) as cursor:
        ids = [row[0] for row in await cursor.fetchall()]
    if not ids:
        return None
    answer = await execute(credentials, lambda youtube: youtube.videos().list(part="snippet,status", id=",".join(ids)))
    found = {item["id"]: item for item in answer.get("items", [])}
    newest = next((found[video_id] for video_id in ids if video_id in found), None)
    if newest is None:
        return None
    snippet, status = newest["snippet"], newest["status"]
    return UploadDefaults(
        privacy=status["privacyStatus"],
        playlist_id=None,
        language=snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage"),
        made_for_kids=status.get("selfDeclaredMadeForKids", status.get("madeForKids", False)),
        category_id=snippet.get("categoryId"),
        tags=snippet.get("tags", []),
    )


async def start(
    db: aiosqlite.Connection,
    video_id: int,
    *,
    channel_id: str,
    title: str,
    description: str,
    thumbnail_id: int | None,
    privacy: str,
    publish_at: datetime | None,
    playlist_id: str | None,
    made_for_kids: bool,
    category_id: str,
    language: str | None,
    tags: list[str],
    checked_upload_ids: list[int],
) -> dict:
    """Record an upload of the video, queued (the caller enqueues it); returns it.

    Refused (UploadRefused) when the video is linked to a channel video already,
    has an upload queued or running, or its file or thumbnail cannot be found.
    """
    youtube_publish.check_texts(title, description)
    if privacy not in PRIVACIES:
        raise ValueError(f"Unknown privacy: {privacy}")
    if publish_at is not None:
        if privacy != "private":
            raise UploadRefused(t('api.errors.youtube_upload.schedule_not_private'))
        youtube_publish.check_future(publish_at)
    if thumbnail_id is not None:
        await youtube_publish.thumbnail_path(db, video_id, thumbnail_id)
    await DirectoryService(db).switch_video_directory(video_id)
    path = await _video_path(db, video_id)
    if not await asyncio.to_thread(os.path.isfile, path):
        raise UploadRefused(t('api.errors.youtube_upload.file_missing', path=path))

    choice = {
        "title": title, "description": description, "thumbnail_id": thumbnail_id, "privacy": privacy,
        "publish_at": publish_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if publish_at else None,
        "playlist_id": playlist_id, "made_for_kids": made_for_kids, "category_id": category_id,
        "language": language, "tags": tags,
    }
    try:
        # One upload per video: the checks and the insert hold the write lock together
        await db.execute("BEGIN IMMEDIATE")
        await channel_credentials(db, channel_id)  # Disconnect and enqueue share the write lock.
        await _video_path(db, video_id)  # Recheck after preparing the file outside the transaction.
        async with db.execute(
            "SELECT 1 FROM youtube_links WHERE video_id = ? AND youtube_video_id IS NOT NULL", (video_id,)
        ) as cursor:
            if await cursor.fetchone():
                raise UploadRefused(t('api.errors.youtube_upload.linked'))
        async with db.execute(
            f"SELECT 1 FROM youtube_uploads WHERE video_id = ? AND {ACTIVE_UPLOAD_SQL}", (video_id,)
        ) as cursor:
            if await cursor.fetchone():
                raise UploadRefused(t('api.errors.youtube_upload.running'))
        uncertain = await unverified(db, video_id)
        if {attempt["id"] for attempt in uncertain} != set(checked_upload_ids):
            raise UploadRefused(t('api.errors.youtube_upload.verify_previous'))
        if uncertain:
            await db.execute(
                "UPDATE youtube_uploads SET final_chunk_pending = 0 "
                "WHERE video_id = ? AND status = 'error' AND final_chunk_pending = 1", (video_id,),
            )
        cursor = await db.execute(
            "INSERT INTO youtube_uploads (video_id, channel_id, request) VALUES (?, ?, ?)",
            (video_id, channel_id, json.dumps(choice, ensure_ascii=False)),
        )
        await db.commit()
    except BaseException:
        await db.rollback()
        raise
    return await get(db, cursor.lastrowid)


async def discard(db: aiosqlite.Connection, upload_id: int) -> None:
    """Forget an upload that could not be queued."""
    await db.execute("DELETE FROM youtube_uploads WHERE id = ? AND status = 'pending'", (upload_id,))
    await db.commit()


async def get(db: aiosqlite.Connection, upload_id: int) -> dict:
    async with db.execute(f"SELECT {_COLUMNS} FROM youtube_uploads WHERE id = ?", (upload_id,)) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise UploadNotFound(upload_id)
    return _row(row)


async def latest(db: aiosqlite.Connection, video_id: int) -> dict | None:
    """The video's newest upload, if it has any."""
    async with db.execute(
        f"SELECT {_COLUMNS} FROM youtube_uploads WHERE video_id = ? ORDER BY id DESC LIMIT 1", (video_id,)
    ) as cursor:
        row = await cursor.fetchone()
    return _row(row) if row else None


async def unverified(db: aiosqlite.Connection, video_id: int) -> list[dict]:
    """Earlier attempts whose final response is missing, including ones followed by a cancelled retry."""
    async with db.execute(
        "SELECT id, channel_id, json_extract(request, '$.title') FROM youtube_uploads "
        "WHERE video_id = ? AND status = 'error' AND final_chunk_pending = 1 ORDER BY id",
        (video_id,),
    ) as cursor:
        return [{"id": row[0], "channel_id": row[1], "title": row[2]} for row in await cursor.fetchall()]


async def cancel(db: aiosqlite.Connection, upload_id: int) -> bool:
    """Stop an upload that YouTube does not have yet; whether it was stopped.

    A queued one is cancelled at once. A running one is 'stopping' until the
    worker stops it at its next chunk, so its video cannot be uploaded again
    while a chunk may still be on its way.
    """
    cursor = await db.execute(
        f"UPDATE youtube_uploads SET status = CASE status WHEN 'pending' THEN 'cancelled' ELSE 'stopping' END, "
        f"updated_at = CURRENT_TIMESTAMP WHERE id = ? AND status IN ({','.join('?' * len(CANCELLABLE))})",
        (upload_id, *CANCELLABLE),
    )
    await db.commit()
    return cursor.rowcount > 0


_COLUMNS = ("id, video_id, channel_id, status, request, bytes_sent, bytes_total, youtube_video_id, "
            "error_message, created_at, updated_at, final_chunk_pending")


def _row(row) -> dict:
    return {
        "id": row[0], "video_id": row[1], "channel_id": row[2], "status": row[3], "request": json.loads(row[4]),
        "bytes_sent": row[5], "bytes_total": row[6], "youtube_video_id": row[7], "error_message": row[8],
        "created_at": row[9], "updated_at": row[10], "needs_verification": row[3] == "error" and bool(row[11]),
    }


async def _video_path(db: aiosqlite.Connection, video_id: int) -> str:
    async with db.execute("SELECT filepath FROM videos WHERE id = ?", (video_id,)) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise UploadNotFound(video_id)
    return row[0]


# =============================================================================
# THE WORKER'S PART
# =============================================================================

async def run(db: aiosqlite.Connection, upload_id: int) -> None:
    """Upload, link, set the thumbnail and the playlist; the outcome is left in the upload's row."""
    upload = await get(db, upload_id)
    choice = upload["request"]
    cursor = await db.execute(
        "UPDATE youtube_uploads SET status = 'uploading', updated_at = CURRENT_TIMESTAMP "
        "WHERE id = ? AND status = 'pending'",
        (upload_id,),
    )
    await db.commit()
    if cursor.rowcount == 0:
        logger.info(f"Upload {upload_id} is {upload['status']}: nothing to do")
        return

    try:
        credentials = await channel_credentials(db, upload["channel_id"])
        # A job queued by an earlier version may already have been linked by hand or by sync.
        async with db.execute("SELECT 1 FROM youtube_links WHERE video_id = ? AND youtube_video_id IS NOT NULL",
                              (upload["video_id"],)) as cursor:
            if await cursor.fetchone():
                raise UploadRefused(t('api.errors.youtube_upload.linked'))
        jpeg = (await youtube_publish.thumbnail_jpeg(db, upload["video_id"], choice["thumbnail_id"])
                if choice["thumbnail_id"] is not None else None)
        await DirectoryService(db).switch_video_directory(upload["video_id"])
        path = await _video_path(db, upload["video_id"])
        item = await _send_file(db, upload, credentials, path, choice)
    except Exception as error:
        await db.rollback()  # Keep the final-chunk marker if recording the link failed.
        await _end(db, upload_id, "error", str(error))
        raise
    if item is None:
        await db.execute(
            "UPDATE youtube_uploads SET status = CASE WHEN final_chunk_pending THEN 'error' ELSE 'cancelled' END, "
            "error_message = CASE WHEN final_chunk_pending THEN ? END, updated_at = CURRENT_TIMESTAMP "
            "WHERE id = ? AND status = 'stopping'",
            (UNCERTAIN_MESSAGE, upload_id),
        )
        await db.commit()
        logger.info(f"Upload {upload_id} stopped between requests")
        return

    status = item["status"]
    uploaded = {"title": item["snippet"]["title"], "privacy": status["privacyStatus"],
                "publish_at": status.get("publishAt"), "playlist_id": None}
    done, failures = {"upload": uploaded}, []
    if jpeg is not None:
        try:
            status = await _wait_for_processing(credentials, item["id"])
            await youtube_publish.set_thumbnail(credentials, item["id"], jpeg)
            done["thumbnail"] = {"thumbnail_id": choice["thumbnail_id"]}
        except YouTubeError as error:
            failures.append(f"the thumbnail was not set: {error}")
    if _defer_visibility(choice):
        if jpeg is not None and "thumbnail" not in done:
            failures.append("the requested publication was held back")
        else:
            try:
                if choice["publish_at"]:
                    youtube_publish.check_future(datetime.fromisoformat(choice["publish_at"]))
                desired = youtube_publish.writable_part("status", status)
                desired["privacyStatus"] = choice["privacy"]
                if choice["publish_at"]:
                    desired["publishAt"] = choice["publish_at"]
                else:
                    desired.pop("publishAt", None)
                answer = await execute(credentials, lambda youtube: youtube.videos().update(
                    part="status", body={"id": item["id"], "status": desired},
                ))
                applied = answer["status"]
                uploaded.update(privacy=applied["privacyStatus"], publish_at=applied.get("publishAt"))
                await db.execute(
                    "UPDATE youtube_videos SET privacy_status = ?, publish_at = ? WHERE youtube_video_id = ?",
                    (uploaded["privacy"], uploaded["publish_at"], item["id"]),
                )
                await db.commit()
            except (YouTubeError, youtube_publish.SendRefused) as error:
                failures.append(f"the requested publication was not applied: {error}")
    if choice["playlist_id"]:
        try:
            await execute(credentials, lambda youtube: youtube.playlistItems().insert(part="snippet", body={
                "snippet": {"playlistId": choice["playlist_id"],
                            "resourceId": {"kind": "youtube#video", "videoId": item["id"]}},
            }))
            uploaded["playlist_id"] = choice["playlist_id"]
        except YouTubeError as error:
            failures.append(f"it was not added to the playlist: {error}")
    await db.execute(
        "INSERT INTO youtube_sends (video_id, youtube_video_id, changes) VALUES (?, ?, ?)",
        (upload["video_id"], item["id"], json.dumps(done, ensure_ascii=False)),
    )
    if failures:
        await _end(db, upload_id, "error", f"Uploaded and linked, but {'; '.join(failures)}")
    else:
        await _end(db, upload_id, "completed", None)


def _defer_visibility(choice: dict) -> bool:
    # A scheduled release can expire during transfer, even without a thumbnail.
    return bool(choice["publish_at"]) or (choice["thumbnail_id"] is not None and choice["privacy"] == "public")


async def _wait_for_processing(credentials, youtube_video_id: str) -> dict:
    """YouTube only applies Shorts thumbnails reliably once processing succeeds."""
    delay = 15
    missing_reads = 0
    while True:  # Bounded by the existing upload task timeout.
        answer = await execute(credentials, lambda youtube: youtube.videos().list(
            part="processingDetails,status,fileDetails", id=youtube_video_id,
            fields="items(processingDetails(processingStatus,processingFailureReason),fileDetails/durationMs,status)",
        ))
        items = answer.get("items", [])
        if items and youtube_publish.thumbnail_ready(items[0]):
            return items[0]["status"]
        if not items or not items[0].get("processingDetails", {}).get("processingStatus"):
            missing_reads += 1
            if missing_reads >= 4:
                raise YouTubeError(f"YouTube has not reported a processing status for {youtube_video_id}")
        else:
            missing_reads = 0
        await asyncio.sleep(delay)
        delay = min(delay * 2, 120)


async def interrupted(db: aiosqlite.Connection, upload_id: int) -> None:
    """The worker is stopping (shutdown, timeout) while the upload runs."""
    await db.execute(f"{INTERRUPTED_SQL} AND id = ?", (*INTERRUPTED_MESSAGES, upload_id))
    await db.commit()


async def _send_file(db: aiosqlite.Connection, upload: dict, credentials, path: str, choice: dict) -> dict | None:
    """The resumable upload, chunk by chunk; YouTube's video, or None when cancelled."""
    upload_id = upload["id"]
    snippet = {"title": choice["title"], "description": choice["description"], "tags": choice["tags"]}
    if choice["category_id"]:
        snippet["categoryId"] = choice["category_id"]
    if choice["language"]:
        snippet["defaultLanguage"] = snippet["defaultAudioLanguage"] = choice["language"]
    privacy = "private" if _defer_visibility(choice) else choice["privacy"]
    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": choice["made_for_kids"]}

    def prepare():
        media = MediaFileUpload(path, chunksize=CHUNK_BYTES, resumable=True)
        request = client(credentials).videos().insert(
            part="snippet,status", body={"snippet": snippet, "status": status}, media_body=media,
        )
        return request, media.size()

    async def still_uploading(column: str, value: int) -> bool:
        """Record how far it got, only while it is still uploading: a cancellation stops it here."""
        cursor = await db.execute(
            f"UPDATE youtube_uploads SET {column} = ?, updated_at = CURRENT_TIMESTAMP "
            "WHERE id = ? AND status = 'uploading'",
            (value, upload_id),
        )
        await db.commit()
        return cursor.rowcount > 0

    request, size = await in_thread(prepare)
    if choice["publish_at"]:
        youtube_publish.check_future(datetime.fromisoformat(choice["publish_at"]))
    # Nothing has gone to YouTube yet: the first chunk opens the upload
    if not await still_uploading("bytes_total", size):
        return None
    async def send_chunk():
        try:
            progress, item = await in_thread(lambda: request.next_chunk(num_retries=CHUNK_RETRIES))
        except YouTubeError:
            # Without a resumable session URL the client never sent any file bytes.
            if request.resumable_uri is None:
                await db.execute("UPDATE youtube_uploads SET final_chunk_pending = 0 WHERE id = ?", (upload_id,))
                await db.commit()
            raise
        if item is not None:
            await db.execute(
                "UPDATE youtube_uploads SET status = 'processing', youtube_video_id = ?, bytes_sent = bytes_total, "
                "final_chunk_pending = 0, updated_at = CURRENT_TIMESTAMP WHERE id = ?", (item["id"], upload_id),
            )
            await _link(db, upload, item)
            await db.commit()
        elif progress.resumable_progress < size and size - sent <= CHUNK_BYTES:
            # YouTube explicitly acknowledged an incomplete file.
            await db.execute("UPDATE youtube_uploads SET final_chunk_pending = 0 WHERE id = ?", (upload_id,))
            await db.commit()
        return progress, item

    sent = 0
    while True:
        if size - sent <= CHUNK_BYTES:
            if not await still_uploading("final_chunk_pending", 1):
                return None
            # Cancelling to_thread does not stop the HTTP request. Drain its result
            # and commit the ID before the worker releases this upload.
            final = asyncio.create_task(send_chunk())
            try:
                progress, item = await asyncio.shield(final)
            except asyncio.CancelledError:
                try:
                    await asyncio.wait_for(final, timeout=FINAL_RESPONSE_GRACE_SECONDS)
                except Exception as error:
                    await db.rollback()
                    logger.warning("Cannot finish recording the last chunk of upload %s during shutdown: %r",
                                   upload_id, error)
                raise
        else:
            progress, item = await send_chunk()
        if item is not None:
            return item
        sent = progress.resumable_progress
        if not await still_uploading("bytes_sent", sent):
            return None


async def _link(db: aiosqlite.Connection, upload: dict, item: dict) -> None:
    """The new channel video in the library's copy of the channel, linked to the local video."""
    snippet, status = item["snippet"], item["status"]
    thumbnails = snippet.get("thumbnails", {})
    thumbnail = thumbnails.get("medium") or thumbnails.get("default")
    # A channel disconnected meanwhile has no copy of its uploads to add it to
    await db.execute(
        """
        INSERT OR REPLACE INTO youtube_videos (
            youtube_video_id, channel_id, title, privacy_status, publish_at, published_at, file_name, thumbnail_url
        ) SELECT ?, ?, ?, ?, ?, ?, NULL, ? WHERE EXISTS (SELECT 1 FROM youtube_channels WHERE channel_id = ?)
        """,
        (item["id"], upload["channel_id"], snippet["title"], status["privacyStatus"], status.get("publishAt"),
         snippet.get("publishedAt"), thumbnail["url"] if thumbnail else None, upload["channel_id"]),
    )
    await db.execute(
        """
        INSERT INTO youtube_links (video_id, channel_id, youtube_video_id, linked_by, uploaded_at) VALUES (?, ?, ?, 'upload', ?)
        ON CONFLICT(video_id) DO UPDATE SET channel_id = excluded.channel_id,
            youtube_video_id = excluded.youtube_video_id, linked_by = 'upload', linked_at = CURRENT_TIMESTAMP,
            uploaded_at = excluded.uploaded_at
        """,
        (upload["video_id"], upload["channel_id"], item["id"], snippet.get("publishedAt")),
    )


async def _end(db: aiosqlite.Connection, upload_id: int, status: str, error_message: str | None) -> None:
    """Close a running upload, a stopping one included (a cancelled one stays cancelled)."""
    await db.execute(
        "UPDATE youtube_uploads SET status = ?, error_message = CASE WHEN final_chunk_pending THEN ? ELSE ? END, "
        "updated_at = CURRENT_TIMESTAMP WHERE id = ? AND status IN ('uploading', 'stopping', 'processing')",
        (status, f"{UNCERTAIN_MESSAGE} {error_message}", error_message, upload_id),
    )
    await db.commit()
