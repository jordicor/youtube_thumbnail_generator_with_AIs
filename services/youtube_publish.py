"""
YouTube Publish

What the app changes in a local video's linked channel video: its title,
description, thumbnail and when it comes out. The video page's YouTube tab
shows the owner what changes and sends nothing until they confirm.

videos.update replaces whole parts, so the snippet and status sent are the
ones YouTube has at that moment with only the owner's changes: tags,
category, language and the rest stay. The thumbnail goes as a 1280x720 JPEG
(thumbnails.set). Every send is written in youtube_sends with what it
replaced, also when only part of it got through.
"""

import asyncio
import io
import json
from datetime import UTC, datetime

import aiosqlite
from googleapiclient.http import MediaIoBaseUpload
from PIL import Image, ImageOps

from i18n.i18n import translate as t
from services.youtube_service import ACTIVE_UPLOAD_SQL, UploadActive, YouTubeError, channel_credentials, execute
from utils import resolve_output_path

# YouTube's limits: titles of 100 characters, descriptions of 5000 bytes, neither with < or >
TITLE_MAX_CHARS = 100
DESCRIPTION_MAX_BYTES = 5000
THUMBNAIL_SIZE = (1280, 720)
VIDEO_PARTS = "snippet,status"
WRITABLE_FIELDS = {
    "snippet": ("title", "description", "categoryId", "tags", "defaultLanguage", "defaultAudioLanguage"),
    "status": ("privacyStatus", "publishAt", "license", "embeddable", "publicStatsViewable",
               "selfDeclaredMadeForKids", "containsSyntheticMedia"),
}
# What publishing can do with a private video: a date, now, or no date
SCHEDULES = ("at", "now", "private")


class NotLinked(LookupError):
    """The local video is linked to no channel video."""


class LinkChanged(ValueError):
    """The owner previewed a different channel video."""


class SendRefused(ValueError):
    """What the owner asked cannot be sent as it is; says why, in the owner's language."""


async def linked_video(db: aiosqlite.Connection, video_id: int) -> dict:
    """The local video's channel video as YouTube has it now.

    Raises NotLinked without a link, ChannelNotFound when its channel is not
    connected, YouTubeError when YouTube refuses or no longer has the video.
    """
    link = await _link(db, video_id)
    item = await _read(await channel_credentials(db, link["channel_id"]), link["youtube_video_id"])
    snippet, status = item["snippet"], item["status"]
    thumbnails = snippet.get("thumbnails", {})
    thumbnail = next((thumbnails[size] for size in ("maxres", "standard", "high", "medium", "default") if size in thumbnails), None)
    return {
        **link,
        "title": snippet["title"],
        "description": snippet.get("description", ""),
        "tag_count": len(snippet.get("tags", [])),
        "channel_title": snippet.get("channelTitle"),
        "privacy_status": status["privacyStatus"],
        "publish_at": status.get("publishAt"),
        "published_at": snippet.get("publishedAt"),
        "thumbnail_url": thumbnail["url"] if thumbnail else None,
    }


async def send(
    db: aiosqlite.Connection,
    video_id: int,
    *,
    youtube_video_id: str,
    title: str | None = None,
    description: str | None = None,
    thumbnail_id: int | None = None,
    schedule: str | None = None,
    publish_at: datetime | None = None,
) -> dict:
    """Change in the linked channel video what is given; returns the send as logged.

    title, description: the new texts. thumbnail_id: one of the video's
    thumbnails. schedule: 'at' (private until publish_at), 'now' (public) or
    'private' (private, no date); only for a private video.
    """
    link = await _link(db, video_id)
    if link["youtube_video_id"] != youtube_video_id:
        raise LinkChanged(t('api.errors.youtube_send.link_changed'))
    async with db.execute(f"SELECT 1 FROM youtube_uploads WHERE video_id = ? AND {ACTIVE_UPLOAD_SQL}",
                          (video_id,)) as cursor:
        if await cursor.fetchone():
            raise UploadActive(video_id)
    check_texts(title, description)
    jpeg = await thumbnail_jpeg(db, video_id, thumbnail_id) if thumbnail_id is not None else None
    credentials = await channel_credentials(db, link["channel_id"])
    item = await _read(credentials, youtube_video_id, for_thumbnail=jpeg is not None)
    if jpeg is not None and not thumbnail_ready(item):
        raise SendRefused(t('api.errors.youtube_send.processing'))
    snippet, status = item["snippet"], item["status"]

    changes = {}
    for field, value in (("title", title), ("description", description)):
        if value is not None and value != snippet.get(field, ""):
            changes[field] = {"before": snippet.get(field, ""), "after": value}
            snippet[field] = value
    if schedule is not None:
        before = _publication(status)
        _schedule(status, schedule, publish_at)
        if _publication(status) != before:
            changes["schedule"] = {"before": before, "after": _publication(status)}
    if not changes and jpeg is None:
        raise SendRefused(t('api.errors.youtube_send.nothing_new'))

    done = {}
    thumbnail_first = jpeg is not None and schedule in ("now", "at")
    try:
        if thumbnail_first:
            await set_thumbnail(credentials, youtube_video_id, jpeg)
            done["thumbnail"] = {"thumbnail_id": thumbnail_id}
        if schedule == "at":
            check_future(publish_at)  # The thumbnail request may have taken us past the release.
        parts = [part for part, fields in (("snippet", ("title", "description")), ("status", ("schedule",)))
                 if any(field in changes for field in fields)]
        if parts:
            body = {"id": youtube_video_id, **{part: writable_part(part, item[part]) for part in parts}}
            await execute(credentials, lambda youtube: youtube.videos().update(part=",".join(parts), body=body))
            done.update(changes)
        if jpeg is not None and not thumbnail_first:
            await set_thumbnail(credentials, link["youtube_video_id"], jpeg)
            done["thumbnail"] = {"thumbnail_id": thumbnail_id}
    except (YouTubeError, SendRefused) as error:
        if not done:
            raise
        await _log(db, video_id, link["youtube_video_id"], done, snippet, status)
        changed = ", ".join(t(f'youtube.send.fields.{field}') for field in done)
        message = t('api.errors.youtube_send.partial', error=str(error), changed=changed)
        if isinstance(error, YouTubeError):
            raise type(error)(message, error.reason) from error
        raise SendRefused(message) from error
    return await _log(db, video_id, link["youtube_video_id"], done, snippet, status)


async def sends(db: aiosqlite.Connection, video_id: int) -> list[dict]:
    """What the app has sent to YouTube for the video, newest first."""
    async with db.execute(
        "SELECT id, youtube_video_id, changes, sent_at FROM youtube_sends WHERE video_id = ? ORDER BY id DESC",
        (video_id,),
    ) as cursor:
        rows = await cursor.fetchall()
    return [
        {"id": row[0], "youtube_video_id": row[1], "changes": json.loads(row[2]), "sent_at": row[3]}
        for row in rows
    ]


async def _link(db: aiosqlite.Connection, video_id: int) -> dict:
    async with db.execute(
        """
        SELECT channel_id, youtube_video_id, linked_by FROM youtube_links
        WHERE video_id = ? AND youtube_video_id IS NOT NULL
        """,
        (video_id,),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise NotLinked(f"Video {video_id} is linked to no YouTube video")
    return {"channel_id": row[0], "youtube_video_id": row[1], "linked_by": row[2]}


async def _read(credentials, youtube_video_id: str, *, for_thumbnail: bool = False) -> dict:
    params = {"part": VIDEO_PARTS, "id": youtube_video_id}
    if for_thumbnail:
        params.update(part=VIDEO_PARTS + ",processingDetails,fileDetails",
                      fields="items(id,snippet,status,processingDetails(processingStatus,processingFailureReason),fileDetails/durationMs)")
    answer = await execute(credentials, lambda youtube: youtube.videos().list(**params))
    items = answer.get("items") or []
    if not items:
        raise YouTubeError(t('api.errors.youtube_video_gone', id=youtube_video_id))
    return items[0]


def thumbnail_ready(item: dict) -> bool:
    details = item.get("processingDetails", {})
    state = details.get("processingStatus")
    upload_status = item.get("status", {}).get("uploadStatus")
    duration_ms = int(item.get("fileDetails", {}).get("durationMs") or 0)
    if upload_status in ("failed", "rejected", "deleted"):
        raise YouTubeError(f"YouTube reports that the video is {upload_status}")
    if state == "succeeded" or (state in (None, "terminated") and upload_status == "processed"):
        return True
    if state is None:
        return False  # A newly uploaded video can appear before its processing details.
    if state == "processing":
        # YouTube Shorts are at most three minutes. Other videos may accept a thumbnail sooner.
        return duration_ms > 180_000
    raise YouTubeError(f"YouTube video processing did not succeed: {details.get('processingFailureReason') or state}")


async def set_thumbnail(credentials, youtube_video_id: str, jpeg: bytes) -> None:
    media = MediaIoBaseUpload(io.BytesIO(jpeg), mimetype="image/jpeg")
    await execute(credentials, lambda youtube: youtube.thumbnails().set(videoId=youtube_video_id, media_body=media))


def check_texts(title: str | None, description: str | None) -> None:
    """Refuse (SendRefused) a title or description YouTube would not take."""
    for name, text in (("title", title), ("description", description)):
        if text is not None and ("<" in text or ">" in text):
            raise SendRefused(t(f'api.errors.youtube_send.{name}_brackets'))
    if title is not None and not title.strip():
        raise SendRefused(t('api.errors.youtube_send.title_empty'))
    if title is not None and len(title) > TITLE_MAX_CHARS:
        raise SendRefused(t('api.errors.youtube_send.title_too_long', count=len(title), max=TITLE_MAX_CHARS))
    if description is not None and len(description.encode("utf-8")) > DESCRIPTION_MAX_BYTES:
        raise SendRefused(t('api.errors.youtube_send.description_too_long', max=DESCRIPTION_MAX_BYTES))


def _publication(status: dict) -> dict:
    return {"privacy_status": status["privacyStatus"], "publish_at": status.get("publishAt")}


def writable_part(part: str, values: dict) -> dict:
    """Retain editable values when replacing a part, without sending YouTube's output-only fields."""
    return {field: values[field] for field in WRITABLE_FIELDS[part] if field in values}


def check_future(publish_at: datetime) -> None:
    if publish_at.tzinfo is None:
        raise ValueError("A publication date needs its time zone")
    if publish_at <= datetime.now(UTC):
        raise SendRefused(t('api.errors.youtube_send.date_passed'))


def _schedule(status: dict, schedule: str, publish_at: datetime | None) -> None:
    """Change status (as read from YouTube) to the schedule asked."""
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule: {schedule}")
    if status["privacyStatus"] != "private":
        raise SendRefused(t('api.errors.youtube_send.not_private'))
    if schedule == "at":
        if publish_at is None:
            raise SendRefused(t('api.errors.youtube_send.date_missing'))
        check_future(publish_at)
        status["publishAt"] = publish_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return
    status.pop("publishAt", None)
    if schedule == "now":
        status["privacyStatus"] = "public"


async def thumbnail_jpeg(db: aiosqlite.Connection, video_id: int, thumbnail_id: int) -> bytes:
    """One of the video's thumbnails as YouTube takes it: a 1280x720 JPEG."""
    return await asyncio.to_thread(_jpeg, await thumbnail_path(db, video_id, thumbnail_id))


async def thumbnail_path(db: aiosqlite.Connection, video_id: int, thumbnail_id: int):
    """The file of one of the video's thumbnails; SendRefused when it is not there."""
    async with db.execute(
        """
        SELECT t.filepath FROM thumbnails t JOIN generation_jobs j ON j.id = t.job_id
        WHERE t.id = ? AND j.video_id = ?
        """,
        (thumbnail_id, video_id),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise SendRefused(t('api.errors.youtube_send.thumbnail_not_found'))
    path = resolve_output_path(row[0])
    if not path.is_file():
        raise SendRefused(t('api.errors.youtube_send.thumbnail_missing', path=str(path)))
    return path


def _jpeg(path) -> bytes:
    with Image.open(path) as image:
        picture = ImageOps.fit(image.convert("RGB"), THUMBNAIL_SIZE, Image.LANCZOS)
    data = io.BytesIO()
    picture.save(data, "JPEG", quality=92)
    return data.getvalue()


async def _log(
    db: aiosqlite.Connection, video_id: int, youtube_video_id: str, changes: dict, snippet: dict, status: dict,
) -> dict:
    """Write the send, and what the channel video now is in the library's copy of it."""
    if changes.keys() - {"thumbnail"}:
        await db.execute(
            "UPDATE youtube_videos SET title = ?, privacy_status = ?, publish_at = ? WHERE youtube_video_id = ?",
            (snippet["title"], status["privacyStatus"], status.get("publishAt"), youtube_video_id),
        )
    cursor = await db.execute(
        "INSERT INTO youtube_sends (video_id, youtube_video_id, changes) VALUES (?, ?, ?)",
        (video_id, youtube_video_id, json.dumps(changes, ensure_ascii=False)),
    )
    await db.commit()
    async with db.execute("SELECT sent_at FROM youtube_sends WHERE id = ?", (cursor.lastrowid,)) as found:
        sent_at = (await found.fetchone())[0]
    return {"id": cursor.lastrowid, "youtube_video_id": youtube_video_id, "changes": changes, "sent_at": sent_at}
