"""
YouTube Videos

The connected channels' uploads as the library sees them, and which local
video is which of them.

Reading a channel's uploads (sync) refreshes its rows of youtube_videos: the
uploads playlist gives the ids (50 a page) and videos.list their title,
visibility, scheduled publication and the name of the file that was uploaded
(fileDetails, which YouTube only gives the owner). About one unit of quota per
50 videos, at most once every SYNC_SECONDS per channel.

A local video is linked (youtube_links) to the channel video uploaded from a
file of the same name, when that name belongs to one local video and one
channel video only and their known durations agree; the owner can also link or unlink any video. A video the
owner unlinked is never linked automatically again. A link whose video is no
longer in its channel (YouTube no longer has it) is dropped. A local video never
linked whose name is the title of one channel video nobody has gets that video
as a suggestion.
"""

import asyncio
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import PurePath
from urllib.parse import unquote

import aiosqlite

from services.youtube_service import (
    ACTIVE_UPLOAD_SQL,
    ChannelNotFound,
    UploadActive,
    YouTubeError,
    channel_credentials,
    execute,
)

# A channel's uploads are read again when the last read is older than this
SYNC_SECONDS = 10 * 60
VIDEO_PARTS = "snippet,status,fileDetails"
# Original file durations may differ by a small amount due to stream rounding.
DURATION_MISMATCH_SQL = "v.duration_seconds > 0 AND y.duration_seconds > 0 AND ABS(v.duration_seconds - y.duration_seconds) > 2"
PAGE_SIZE = 50  # The most playlistItems.list and videos.list give in one call

# Library conditions on a local video (alias v): linked to a channel video, and
# linked with thumbnails made after the video was uploaded and after the last
# thumbnail the app got to YouTube (a send of other changes, or one whose
# thumbnail failed, leaves them new)
LINKED_SQL = "EXISTS (SELECT 1 FROM youtube_links l WHERE l.video_id = v.id AND l.youtube_video_id IS NOT NULL)"
PENDING_SQL = """EXISTS (
    SELECT 1 FROM youtube_links l JOIN youtube_videos y ON y.youtube_video_id = l.youtube_video_id
    JOIN generation_jobs j ON j.video_id = l.video_id JOIN thumbnails t ON t.job_id = j.id
    WHERE l.video_id = v.id AND (
        t.created_at > datetime(COALESCE(l.uploaded_at, y.published_at))
        OR EXISTS (
            SELECT 1 FROM youtube_uploads u WHERE u.video_id = l.video_id AND u.youtube_video_id = l.youtube_video_id
              AND u.status = 'error' AND json_extract(u.request, '$.thumbnail_id') = t.id
        )
    ) AND t.created_at > COALESCE((
          SELECT MAX(s.sent_at) FROM youtube_sends s
          WHERE s.video_id = l.video_id AND s.youtube_video_id = l.youtube_video_id
            AND json_extract(s.changes, '$.thumbnail') IS NOT NULL
      ), '')
)"""

# The library's channel view: which of a channel video (as channel_videos lists
# it) each filter keeps. Private ones are split by whether they have a date.
CHANNEL_FILTERS = {
    "all": lambda video: True,
    "scheduled": lambda video: video["privacy_status"] == "private" and video["publish_at"] is not None,
    "public": lambda video: video["privacy_status"] == "public",
    "private": lambda video: video["privacy_status"] == "private" and video["publish_at"] is None,
    "in_folders": lambda video: video["video"] is not None,
    "only_youtube": lambda video: video["video"] is None,
    "pending": lambda video: video["video"] is not None and video["video"]["pending"],
}
CHANNEL_SORTS = ("upcoming", "recent")

# One read at a time: two pages opening the library at once read the channel once
_sync_lock = asyncio.Lock()


class NotFound(LookupError):
    """The local video, or the channel video, does not exist."""


class LinkConflict(Exception):
    """Another local video is already linked to that channel video."""

    def __init__(self, youtube_video_id: str, filename: str):
        super().__init__(f"{filename} is already linked to the YouTube video {youtube_video_id}")
        self.filename = filename


async def sync(db: aiosqlite.Connection, force: bool = False, channel_id: str | None = None) -> dict:
    """Read again the uploads of the channels last read more than SYNC_SECONDS
    ago (every channel with force; only one with channel_id), then link local
    videos by file name.

    Returns whether anything the library shows changed, how many videos were
    linked by file name and how many links were dropped because their video
    left the channel.
    """
    async with _sync_lock:
        async with db.execute(
            """
            SELECT channel_id, uploads_playlist_id, title FROM youtube_channels
            WHERE (? IS NULL OR channel_id = ?)
              AND (? OR videos_synced_at IS NULL OR videos_synced_at < datetime('now', ?))
            """,
            (channel_id, channel_id, force, f"-{SYNC_SECONDS} seconds"),
        ) as cursor:
            stale = await cursor.fetchall()

        changed, dropped, errors = False, 0, []
        single_channel = channel_id is not None
        for channel_id, playlist_id, title in stale:
            try:
                credentials = await channel_credentials(db, channel_id)
            except ChannelNotFound:
                continue  # Disconnected since it was listed
            try:
                uploads = await _read_uploads(credentials, playlist_id)
                gone = await _check_unlisted_links(db, credentials, channel_id, uploads)
            except YouTubeError as error:
                failure = type(error)(f"{title}: {error}", error.reason)
                if single_channel:
                    raise failure from error
                errors.append(failure)
                continue
            # Written first, it takes SQLite's write lock: a channel disconnected
            # while it was being read is left alone, and so are its links
            cursor = await db.execute(
                "UPDATE youtube_channels SET videos_synced_at = CURRENT_TIMESTAMP WHERE channel_id = ?", (channel_id,)
            )
            if cursor.rowcount == 0:
                await db.commit()
                continue
            dropped += await _drop_links(db, channel_id, gone)
            changed |= await _replace_uploads(db, channel_id, uploads)
            await db.commit()

        # Correct old filename links too when both sides' durations become available.
        cursor = await db.execute(f"""
            DELETE FROM youtube_links WHERE linked_by = 'file_name' AND EXISTS (
                SELECT 1 FROM videos v JOIN youtube_videos y ON y.youtube_video_id = youtube_links.youtube_video_id
                WHERE v.id = youtube_links.video_id AND {DURATION_MISMATCH_SQL}
            ) AND NOT EXISTS (SELECT 1 FROM youtube_uploads WHERE video_id = youtube_links.video_id AND {ACTIVE_UPLOAD_SQL})
        """)
        dropped += cursor.rowcount
        linked = await _link_by_file_name(db)
        await db.commit()
    result = {"changed": changed or bool(linked) or bool(dropped), "linked": linked, "unlinked": dropped}
    if errors and len(errors) == len(stale) and not result["changed"]:
        if len(errors) == 1:
            raise errors[0]
        raise YouTubeError(" · ".join(str(error) for error in errors))
    if errors:
        result["errors"] = [str(error) for error in errors]
    return result


async def _read_uploads(credentials, playlist_id: str) -> list[tuple]:
    """Every video of the uploads playlist, as rows of youtube_videos (without the channel)."""
    ids, page = [], None
    while True:
        answer = await execute(credentials, lambda youtube, page=page: youtube.playlistItems().list(
            part="contentDetails", playlistId=playlist_id, maxResults=PAGE_SIZE, pageToken=page,
        ))
        ids += [item["contentDetails"]["videoId"] for item in answer.get("items", [])]
        page = answer.get("nextPageToken")
        if not page:
            break
    # The uploads playlist can list a video more than once
    return await _read_video_rows(credentials, list(dict.fromkeys(ids)))


async def _read_video_rows(credentials, ids: list[str]) -> list[tuple]:
    rows = []
    for start in range(0, len(ids), PAGE_SIZE):
        batch = ",".join(ids[start:start + PAGE_SIZE])
        answer = await execute(credentials, lambda youtube, batch=batch: youtube.videos().list(
            part=VIDEO_PARTS, id=batch,
        ))
        rows += [_upload_row(item) for item in answer.get("items", [])]
    return rows


def _upload_row(item: dict) -> tuple:
    snippet, status = item["snippet"], item["status"]
    thumbnails = snippet.get("thumbnails", {})
    thumbnail = thumbnails.get("medium") or thumbnails.get("default")
    file = item.get("fileDetails", {})
    return (
        item["id"], snippet["title"], status["privacyStatus"], status.get("publishAt"),
        snippet.get("publishedAt"), file.get("fileName"), thumbnail["url"] if thumbnail else None,
        int(file["durationMs"]) / 1000 if file.get("durationMs") is not None else None,
    )


async def _replace_uploads(db: aiosqlite.Connection, channel_id: str, uploads: list[tuple]) -> bool:
    """Update the cache, preserving a worker's newly linked upload if it appeared during the read."""
    async with db.execute(
        """SELECT youtube_video_id, title, privacy_status, publish_at, published_at, file_name, thumbnail_url,
                  duration_seconds FROM youtube_videos WHERE channel_id = ?""", (channel_id,),
    ) as cursor:
        before = {row[0]: row for row in await cursor.fetchall()}
    changed = [row for row in uploads if row != before.get(row[0])]
    await db.executemany(
        """
        INSERT INTO youtube_videos (youtube_video_id, title, privacy_status, publish_at, published_at, file_name,
                                   thumbnail_url, duration_seconds, channel_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(youtube_video_id) DO UPDATE SET title=excluded.title, privacy_status=excluded.privacy_status,
            publish_at=excluded.publish_at, published_at=excluded.published_at, file_name=excluded.file_name,
            thumbnail_url=excluded.thumbnail_url, duration_seconds=excluded.duration_seconds
        """, [(*row, channel_id) for row in changed],
    )
    missing = before.keys() - {row[0] for row in uploads}
    removed = await db.executemany(
        "DELETE FROM youtube_videos WHERE youtube_video_id = ? AND NOT EXISTS ("
        "SELECT 1 FROM youtube_links WHERE youtube_video_id = youtube_videos.youtube_video_id)",
        [(video_id,) for video_id in missing],
    )
    # A reconnected channel may supply an earlier date than the link time known during migration.
    await db.execute("""
        UPDATE youtube_links AS l SET uploaded_at = y.published_at FROM youtube_videos AS y
        WHERE l.channel_id = ? AND l.youtube_video_id = y.youtube_video_id AND y.published_at IS NOT NULL
          AND (l.uploaded_at IS NULL OR datetime(y.published_at) < datetime(l.uploaded_at))
    """, (channel_id,))
    return bool(changed or removed.rowcount)


async def _check_unlisted_links(db: aiosqlite.Connection, credentials, channel_id: str, uploads: list[tuple]) -> list[str]:
    """Include linked videos that YouTube still has but has not listed yet. Return confirmed missing IDs."""
    listed = {row[0] for row in uploads}
    async with db.execute(
        "SELECT youtube_video_id FROM youtube_links WHERE channel_id = ? AND youtube_video_id IS NOT NULL",
        (channel_id,),
    ) as cursor:
        missing = [row[0] for row in await cursor.fetchall() if row[0] not in listed]
    found = await _read_video_rows(credentials, missing)
    uploads.extend(found)
    existing = {row[0] for row in found}
    return [video_id for video_id in missing if video_id not in existing]


async def _drop_links(db: aiosqlite.Connection, channel_id: str, youtube_video_ids: list[str]) -> int:
    if not youtube_video_ids:
        return 0
    cursor = await db.execute(
        f"DELETE FROM youtube_links WHERE channel_id = ? AND youtube_video_id IN ({','.join('?' * len(youtube_video_ids))}) "
        "AND (linked_by != 'upload' OR linked_at < datetime('now', ?)) "
        f"AND NOT EXISTS (SELECT 1 FROM youtube_uploads WHERE video_id = youtube_links.video_id AND {ACTIVE_UPLOAD_SQL})",
        (channel_id, *youtube_video_ids, f"-{SYNC_SECONDS} seconds"),
    )
    return cursor.rowcount


async def _link_by_file_name(db: aiosqlite.Connection) -> int:
    """Link each never linked local video to the free channel video uploaded
    from a file of its name, when neither side has another of that name.
    Videos of a removed folder (no directory) are not in the library: left out."""
    async with db.execute(
        """
        SELECT id, filename FROM videos
        WHERE directory_id IS NOT NULL AND id NOT IN (SELECT video_id FROM youtube_links)
        """
    ) as cursor:
        local = _by_key(await cursor.fetchall(), lambda row: row[1].casefold())
    async with db.execute(
        """
        SELECT youtube_video_id, channel_id, file_name FROM youtube_videos
        WHERE file_name IS NOT NULL AND youtube_video_id NOT IN (
            SELECT youtube_video_id FROM youtube_links WHERE youtube_video_id IS NOT NULL
        )
        """
    ) as cursor:
        remote = _by_key(await cursor.fetchall(), lambda row: row[2].casefold())

    links = [
        (videos[0][0], remote[name][0][1], remote[name][0][0])
        for name, videos in local.items()
        if len(videos) == 1 and len(remote.get(name, ())) == 1
    ]
    cursor = await db.executemany(
        "INSERT INTO youtube_links (video_id, channel_id, youtube_video_id, linked_by, uploaded_at) "
        "SELECT v.id, y.channel_id, y.youtube_video_id, 'file_name', y.published_at FROM videos v, youtube_videos y "
        "WHERE v.id = ? AND y.channel_id = ? AND y.youtube_video_id = ? "
        f"AND NOT COALESCE(({DURATION_MISMATCH_SQL}), 0) AND NOT EXISTS ("
        f"SELECT 1 FROM youtube_uploads WHERE video_id = v.id AND {ACTIVE_UPLOAD_SQL}) ON CONFLICT DO NOTHING",
        links,
    )
    return cursor.rowcount


def _by_key(rows, key) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(key(row), []).append(row)
    return grouped


def _comparable(text: str) -> str:
    """Text as compared for suggestions: without accents, case, punctuation or extra spaces."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", plain.casefold()))


def file_title(filename: str) -> str:
    """A local file's name as a title: without extension, its percent escapes decoded."""
    return unquote(PurePath(filename).stem)


async def library_state(db: aiosqlite.Connection, videos: list[dict]) -> dict[int, dict]:
    """What the library shows of YouTube for these videos (dicts with id and filename).

    By video id: {"link": ...} for a linked video (its channel video as last
    read, or only its id when its channel is not connected; whether the app
    sent it anything, and whether it has thumbnails YouTube has not got, see
    PENDING_SQL), {"suggestion": ...} for a never linked video whose name is
    the title of one free channel video. Videos with neither are left out.
    """
    if not videos:
        return {}
    ids = [video["id"] for video in videos]
    async with db.execute(
        f"""
        SELECT l.video_id, l.youtube_video_id, l.linked_by, y.title, y.privacy_status, y.publish_at,
               EXISTS (SELECT 1 FROM youtube_sends s
                       WHERE s.video_id = l.video_id AND s.youtube_video_id = l.youtube_video_id) AS sent,
               {PENDING_SQL} AS pending
        FROM videos v JOIN youtube_links l ON l.video_id = v.id
        LEFT JOIN youtube_videos y ON y.youtube_video_id = l.youtube_video_id
        WHERE v.id IN ({','.join('?' * len(ids))})
        """,
        ids,
    ) as cursor:
        rows = await cursor.fetchall()

    state: dict[int, dict] = {}
    for video_id, youtube_video_id, linked_by, title, privacy_status, publish_at, sent, pending in rows:
        if youtube_video_id is not None:
            state[video_id] = {"link": {
                "youtube_video_id": youtube_video_id, "linked_by": linked_by, "title": title,
                "privacy_status": privacy_status, "publish_at": publish_at,
                "sent": bool(sent), "pending": bool(pending),
            }}

    with_row = {row[0] for row in rows}
    never_linked = [video for video in videos if video["id"] not in with_row]
    if never_linked:
        free = await _free_titles(db)
        for video in never_linked:
            match = free.get(_comparable(file_title(video["filename"])))
            if match:
                state[video["id"]] = {"suggestion": match}
    return state


async def video_state(db: aiosqlite.Connection, video_id: int) -> dict:
    """One local video's link or suggestion, as library_state gives them ({} for neither)."""
    async with db.execute("SELECT id, filename FROM videos WHERE id = ?", (video_id,)) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise NotFound(f"Video not found: {video_id}")
    return (await library_state(db, [{"id": row[0], "filename": row[1]}])).get(video_id, {})


async def channel_videos(
    db: aiosqlite.Connection,
    channel_id: str | None = None,
    filter_name: str = "all",
    sort: str = "upcoming",
    search: str | None = None,
    skip: int = 0,
    limit: int = 48,
) -> dict:
    """The videos of one connected channel (or of every one) as last read, for
    the library's channel view and for choosing which one a local video is.

    Each video comes with the local video linked to it (its folder, thumbnails,
    and whether the app sent it anything or it has thumbnails YouTube has not
    got, see PENDING_SQL) or, for a channel video nobody has, the never linked
    local video whose name is its title, when only that one is. The search
    looks in titles and linked file names without accents or case. Returns the
    page asked for, how many the filter keeps, and how many each filter keeps
    (all with the search applied).
    """
    async with db.execute(
        f"""
        SELECT y.youtube_video_id, y.channel_id, y.title, y.privacy_status, y.publish_at, y.published_at,
               y.thumbnail_url, v.id, v.filename, v.status, v.duration_seconds,
               (SELECT COUNT(*) FROM thumbnails t JOIN generation_jobs j ON j.id = t.job_id
                WHERE j.video_id = v.id) AS thumbnail_count,
               d.id, d.name, d.path,
               EXISTS (SELECT 1 FROM youtube_sends s
                       WHERE s.video_id = v.id AND s.youtube_video_id = y.youtube_video_id) AS sent,
               {PENDING_SQL} AS pending
        FROM youtube_videos y
        LEFT JOIN youtube_links l ON l.youtube_video_id = y.youtube_video_id
        LEFT JOIN videos v ON v.id = l.video_id
        LEFT JOIN directories d ON d.id = v.directory_id
        WHERE ? IS NULL OR y.channel_id = ?
        """,
        (channel_id, channel_id),
    ) as cursor:
        rows = await cursor.fetchall()
    videos = [_channel_video(row) for row in rows]

    if search:
        wanted, literal = _comparable(search), search.casefold()

        def found(text: str) -> bool:
            # A search of only signs (a "?", an emoji) is looked for as typed
            return wanted in _comparable(text) if wanted else literal in text.casefold()

        videos = [
            video for video in videos
            if found(video["title"]) or (video["video"] and found(file_title(video["video"]["filename"])))
        ]
    counts = {name: sum(1 for video in videos if keeps(video)) for name, keeps in CHANNEL_FILTERS.items()}
    kept = _sorted([video for video in videos if CHANNEL_FILTERS[filter_name](video)], sort)
    page = kept[skip:skip + limit]
    await _suggest_local_videos(db, page)
    return {"videos": page, "total": len(kept), "counts": counts}


def _channel_video(row) -> dict:
    (youtube_video_id, channel_id, title, privacy_status, publish_at, published_at, thumbnail_url,
     video_id, filename, status, duration_seconds, thumbnail_count,
     directory_id, directory_name, directory_path, sent, pending) = row
    video = None
    if video_id is not None:
        video = {
            "id": video_id, "filename": filename, "status": status, "duration_seconds": duration_seconds,
            "thumbnail_count": thumbnail_count, "sent": bool(sent), "pending": bool(pending),
            # A video of a removed folder keeps its row without one
            "directory": None if directory_id is None
            else {"id": directory_id, "name": directory_name, "path": directory_path},
        }
    return {
        "youtube_video_id": youtube_video_id, "channel_id": channel_id, "title": title,
        "privacy_status": privacy_status, "publish_at": publish_at, "published_at": published_at,
        "thumbnail_url": thumbnail_url, "video": video, "suggestion": None,
    }


def _coming(video: dict, now: datetime) -> bool:
    """A private video with a publication date still ahead."""
    return video["publish_at"] is not None and datetime.fromisoformat(video["publish_at"]) > now


def _sorted(videos: list[dict], sort: str) -> list[dict]:
    """upcoming: those still to come out, soonest first, then the rest by when
    they came out (or will), newest first. recent: by upload, newest first."""
    if sort == "recent":
        return sorted(videos, key=lambda video: video["published_at"] or "", reverse=True)
    now = datetime.now(timezone.utc)
    coming = sorted((video for video in videos if _coming(video, now)), key=lambda video: video["publish_at"])
    rest = sorted(
        (video for video in videos if not _coming(video, now)),
        key=lambda video: video["publish_at"] or video["published_at"] or "", reverse=True,
    )
    return coming + rest


async def _suggest_local_videos(db: aiosqlite.Connection, videos: list[dict]) -> None:
    """Give each channel video nobody has the never linked local video whose
    name is its title, when that title is no other free channel video's and
    that name no other local video's (as the library suggests it the other way)."""
    free = [video for video in videos if video["video"] is None]
    if not free:
        return
    titles = await _free_titles(db)
    async with db.execute(
        """
        SELECT id, filename FROM videos
        WHERE directory_id IS NOT NULL AND id NOT IN (SELECT video_id FROM youtube_links)
        """
    ) as cursor:
        local = _by_key(await cursor.fetchall(), lambda row: _comparable(file_title(row[1])))
    for video in free:
        key = _comparable(video["title"])
        same = local.get(key, ())
        if key and len(same) == 1 and titles.get(key, {}).get("youtube_video_id") == video["youtube_video_id"]:
            video["suggestion"] = {"id": same[0][0], "filename": same[0][1]}


async def _free_titles(db: aiosqlite.Connection) -> dict[str, dict]:
    """Channel videos no local video is linked to, by comparable title (titles several share are left out)."""
    async with db.execute(
        """
        SELECT youtube_video_id, title FROM youtube_videos
        WHERE youtube_video_id NOT IN (SELECT youtube_video_id FROM youtube_links WHERE youtube_video_id IS NOT NULL)
        """
    ) as cursor:
        by_title = _by_key(await cursor.fetchall(), lambda row: _comparable(row[1]))
    return {
        key: {"youtube_video_id": rows[0][0], "title": rows[0][1]}
        for key, rows in by_title.items()
        if key and len(rows) == 1
    }


async def link(db: aiosqlite.Connection, video_id: int, youtube_video_id: str) -> None:
    """The owner says the local video is this channel video."""
    await _require_video(db, video_id)
    async with db.execute(
        "SELECT channel_id FROM youtube_videos WHERE youtube_video_id = ?", (youtube_video_id,)
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise NotFound(f"The YouTube video {youtube_video_id} is not in a connected channel")
    async with db.execute(
        """
        SELECT v.filename FROM youtube_links l JOIN videos v ON v.id = l.video_id
        WHERE l.youtube_video_id = ? AND l.video_id != ?
        """,
        (youtube_video_id, video_id),
    ) as cursor:
        other = await cursor.fetchone()
    if other is not None:
        raise LinkConflict(youtube_video_id, other[0])
    await _set_link(db, video_id, row[0], youtube_video_id)


async def unlink(db: aiosqlite.Connection, video_id: int) -> None:
    """The owner says the local video is none of the channel videos (for now)."""
    await _require_video(db, video_id)
    await _set_link(db, video_id, None, None)


async def _set_link(db: aiosqlite.Connection, video_id: int, channel_id: str | None, youtube_video_id: str | None):
    cursor = await db.execute(
        f"""
        INSERT INTO youtube_links (video_id, channel_id, youtube_video_id, linked_by, uploaded_at)
        SELECT ?, ?, ?, 'owner', (SELECT published_at FROM youtube_videos WHERE youtube_video_id = ?) WHERE NOT EXISTS (
            SELECT 1 FROM youtube_uploads WHERE video_id = ? AND {ACTIVE_UPLOAD_SQL}
        )
        ON CONFLICT(video_id) DO UPDATE SET
            channel_id = excluded.channel_id, youtube_video_id = excluded.youtube_video_id,
            linked_by = 'owner', linked_at = CURRENT_TIMESTAMP, uploaded_at = CASE
                WHEN youtube_links.youtube_video_id = excluded.youtube_video_id
                THEN COALESCE(youtube_links.uploaded_at, excluded.uploaded_at) ELSE excluded.uploaded_at END
        """,
        (video_id, channel_id, youtube_video_id, youtube_video_id, video_id),
    )
    await db.commit()
    if cursor.rowcount == 0:
        raise UploadActive(video_id)


async def _require_video(db: aiosqlite.Connection, video_id: int) -> None:
    async with db.execute("SELECT 1 FROM videos WHERE id = ?", (video_id,)) as cursor:
        if await cursor.fetchone() is None:
            raise NotFound(f"Video not found: {video_id}")
