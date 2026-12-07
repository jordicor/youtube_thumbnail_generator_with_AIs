"""The channel's videos in the library: reading the uploads, linking local videos to them.

YouTube is never called: playlistItems.list and videos.list are answered from a
made-up channel, two videos a page so that paging is exercised.
"""

import json

import pytest

from services import youtube_videos

CHANNEL_ID = "UCexampleChannel00000001"
CREDENTIALS = json.dumps({
    "token": "access", "refresh_token": "refresh", "client_id": "test-client", "client_secret": "test-secret",
    "token_uri": "https://oauth2.googleapis.com/token",
})


def _upload(video_id, title, file_name, privacy="public", publish_at=None):
    status = {"privacyStatus": privacy}
    if publish_at:
        status["publishAt"] = publish_at
    return {
        "id": video_id,
        "snippet": {
            "title": title, "publishedAt": "2026-11-01T10:00:00Z",
            "thumbnails": {"medium": {"url": f"https://i.example/{video_id}.jpg"}},
        },
        "status": status,
        "fileDetails": {"fileName": file_name},
    }


UPLOADS = [
    _upload("yt-clip", "Clip? uno", "Clip%3F uno.mp4"),
    _upload("yt-dos", "Mi vídeo dos", "dos.mp4", privacy="private", publish_at="2026-12-20T17:00:00Z"),
    _upload("yt-frases", "FRASES DE MADRE", "export_final.mp4", privacy="unlisted"),
    _upload("yt-rep-a", "Repetido A", "repetido.mp4"),
    _upload("yt-rep-b", "Repetido B", "repetido.mp4"),
]
LOCAL = ["Clip%3F uno.mp4", "DOS.mp4", "Frases de madre.mp4", "repetido.mp4", "suelto.mp4"]


class _Resource:
    def __init__(self, name):
        self.name = name

    def list(self, **params):
        return self.name, params


class _YouTube:
    def playlistItems(self):
        return _Resource("playlistItems")

    def videos(self):
        return _Resource("videos")


@pytest.fixture
def channel(monkeypatch):
    """The channel's uploads (editable) and the calls made to YouTube."""
    # not_listed: videos YouTube has that the uploads playlist does not list (yet)
    state = {"uploads": list(UPLOADS), "calls": [], "while_reading": None, "not_listed": {}}

    async def execute(credentials, request):
        name, params = request(_YouTube())
        state["calls"].append(name)
        hook, state["while_reading"] = state["while_reading"], None
        if hook:
            await hook()
        if name == "playlistItems":
            assert params["playlistId"] == "UUexampleChannel00000001"
            start = int(params["pageToken"] or 0)
            # YouTube's uploads playlist can list a video twice
            ids = [upload["id"] for upload in state["uploads"]] + ["yt-clip"]
            answer = {"items": [{"contentDetails": {"videoId": video_id}} for video_id in ids[start:start + 2]]}
            if start + 2 < len(ids):
                answer["nextPageToken"] = str(start + 2)
            return answer
        # maxResults does not go with id
        assert params.keys() == {"part", "id"}
        wanted = params["id"].split(",")
        assert params["part"] == "snippet,status,fileDetails"
        known = {**state["not_listed"], **{upload["id"]: upload for upload in state["uploads"]}}
        return {"items": [known[video_id] for video_id in wanted if video_id in known]}

    monkeypatch.setattr(youtube_videos, "execute", execute)
    return state


@pytest.fixture
async def library(test_db, channel):
    """A folder of local videos and a connected channel; returns the folder and the videos by name."""
    cursor = await test_db.execute("INSERT INTO directories (path, name) VALUES ('/videos', 'videos')")
    directory_id = cursor.lastrowid
    ids = {}
    for name in LOCAL:
        cursor = await test_db.execute(
            "INSERT INTO videos (filename, filepath, status, directory_id) VALUES (?, ?, 'analyzed', ?)",
            (name, f"/videos/{name}", directory_id),
        )
        ids[name] = cursor.lastrowid
    await test_db.execute(
        "INSERT INTO youtube_channels (channel_id, title, uploads_playlist_id, credentials) VALUES (?, ?, ?, ?)",
        (CHANNEL_ID, "Example Channel", "UUexampleChannel00000001", CREDENTIALS),
    )
    await test_db.commit()
    return directory_id, ids


async def _listing(client, directory_id, status="all"):
    response = await client.get(f"/api/directories/{directory_id}/videos", params={"status": status})
    assert response.status_code == 200, response.text
    return response.json()


def _youtube_by_name(listing):
    return {video["filename"]: video["youtube"] for video in listing["videos"]}


async def _sync_again(client, test_db):
    """Read the channel again, as if its last read were old."""
    await test_db.execute("UPDATE youtube_channels SET videos_synced_at = NULL")
    await test_db.commit()
    response = await client.post("/api/youtube/sync")
    assert response.status_code == 200, response.text
    return response.json()


async def test_reading_the_channel_links_videos_by_file_name(client, library, channel, test_db):
    directory_id, _ = library

    response = await client.post("/api/youtube/sync")
    assert response.json() == {"changed": True, "linked": 2, "unlinked": 0}
    assert channel["calls"] == ["playlistItems"] * 3 + ["videos"]

    listing = await _listing(client, directory_id)
    youtube = _youtube_by_name(listing)
    assert youtube["Clip%3F uno.mp4"] == {"link": {
        "youtube_video_id": "yt-clip", "linked_by": "file_name", "title": "Clip? uno",
        "privacy_status": "public", "publish_at": None, "sent": False, "pending": False,
    }, "suggestion": None}
    # File names are compared without case
    assert youtube["DOS.mp4"]["link"]["publish_at"] == "2026-12-20T17:00:00Z"
    # Not the same file, but the title is this file's name
    assert youtube["Frases de madre.mp4"] == {
        "link": None, "suggestion": {"youtube_video_id": "yt-frases", "title": "FRASES DE MADRE"},
    }
    # Two channel videos were uploaded from a file of that name: the owner chooses
    assert youtube["repetido.mp4"] is None
    assert youtube["suelto.mp4"] is None

    assert listing["counts"]["youtube_linked"] == 2
    assert listing["counts"]["youtube_pending"] == 0
    assert listing["counts"]["youtube_unlinked"] == 3
    linked = await _listing(client, directory_id, "youtube_linked")
    assert {video["filename"] for video in linked["videos"]} == {"Clip%3F uno.mp4", "DOS.mp4"}

    # Read a moment ago: YouTube is not asked again
    response = await client.post("/api/youtube/sync")
    assert response.json() == {"changed": False, "linked": 0, "unlinked": 0}
    assert len(channel["calls"]) == 4


async def test_the_owner_links_and_unlinks(client, library, channel, test_db):
    directory_id, ids = library
    await client.post("/api/youtube/sync")

    response = await client.put(f"/api/youtube/links/{ids['Frases de madre.mp4']}", json={"youtube_video_id": "yt-frases"})
    assert response.status_code == 204
    link = _youtube_by_name(await _listing(client, directory_id))["Frases de madre.mp4"]["link"]
    assert (link["youtube_video_id"], link["linked_by"], link["privacy_status"]) == ("yt-frases", "owner", "unlisted")

    # A channel video is one local video only
    response = await client.put(f"/api/youtube/links/{ids['suelto.mp4']}", json={"youtube_video_id": "yt-frases"})
    assert response.status_code == 409
    assert "Frases de madre" in response.json()["detail"]
    assert (await client.put(f"/api/youtube/links/{ids['suelto.mp4']}", json={"youtube_video_id": "yt-none"})).status_code == 404
    assert (await client.put("/api/youtube/links/999999", json={"youtube_video_id": "yt-rep-a"})).status_code == 404

    # Unlinked by the owner: never linked by file name again
    assert (await client.delete(f"/api/youtube/links/{ids['Clip%3F uno.mp4']}")).status_code == 204
    assert (await _sync_again(client, test_db))["linked"] == 0
    youtube = _youtube_by_name(await _listing(client, directory_id))
    assert youtube["Clip%3F uno.mp4"] is None


async def test_a_refused_suggestion_is_not_made_again(client, library, channel, test_db):
    directory_id, ids = library
    await client.post("/api/youtube/sync")
    assert _youtube_by_name(await _listing(client, directory_id))["Frases de madre.mp4"]["suggestion"]

    assert (await client.delete(f"/api/youtube/links/{ids['Frases de madre.mp4']}")).status_code == 204
    await _sync_again(client, test_db)
    assert _youtube_by_name(await _listing(client, directory_id))["Frases de madre.mp4"] is None


async def test_videos_of_a_removed_folder_are_not_linked(client, library, channel, test_db):
    _, ids = library
    # Its folder was removed from the library: only the video's row is left
    await test_db.execute("UPDATE videos SET directory_id = NULL WHERE id = ?", (ids["DOS.mp4"],))
    await test_db.commit()

    assert (await client.post("/api/youtube/sync")).json()["linked"] == 1
    async with test_db.execute("SELECT COUNT(*) FROM youtube_links WHERE video_id = ?", (ids["DOS.mp4"],)) as cursor:
        assert (await cursor.fetchone())[0] == 0


async def test_a_channel_disconnected_while_it_is_read_keeps_its_links(client, library, channel, test_db):
    _, _ = library
    await client.post("/api/youtube/sync")

    async def disconnect():
        assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 204

    channel["uploads"] = []
    channel["while_reading"] = disconnect
    assert await _sync_again(client, test_db) == {"changed": False, "linked": 0, "unlinked": 0}
    async with test_db.execute("SELECT COUNT(*) FROM youtube_links WHERE youtube_video_id IS NOT NULL") as cursor:
        assert (await cursor.fetchone())[0] == 2


@pytest.mark.parametrize("params", [{}, {"channel": CHANNEL_ID}])
async def test_a_failed_read_names_its_channel(client, library, monkeypatch, params):
    from services.youtube_service import YouTubeError

    async def execute(credentials, request):
        raise YouTubeError("The request cannot be completed because you have exceeded your quota.", "quotaExceeded")

    monkeypatch.setattr(youtube_videos, "execute", execute)
    response = await client.post("/api/youtube/sync", params=params)
    assert response.status_code == 502
    assert response.json()["detail"].startswith("Example Channel: The request cannot be completed")


async def test_a_video_that_leaves_the_channel_is_unlinked(client, library, channel, test_db):
    directory_id, _ = library
    await client.post("/api/youtube/sync")

    channel["uploads"] = [upload for upload in channel["uploads"] if upload["id"] != "yt-dos"]
    # Not listed yet, but YouTube has it (just uploaded): it stays linked
    channel["not_listed"] = {"yt-dos": _upload("yt-dos", "Still processing", "dos.mp4", "private")}
    assert await _sync_again(client, test_db) == {"changed": True, "linked": 0, "unlinked": 0}
    link = _youtube_by_name(await _listing(client, directory_id))["DOS.mp4"]["link"]
    assert (link["youtube_video_id"], link["title"], link["privacy_status"]) == ("yt-dos", "Still processing", "private")
    assert (await _sync_again(client, test_db))["changed"] is False

    channel["not_listed"] = {}
    assert await _sync_again(client, test_db) == {"changed": True, "linked": 0, "unlinked": 1}
    assert _youtube_by_name(await _listing(client, directory_id))["DOS.mp4"] is None


async def test_disconnecting_keeps_the_links(client, library, channel, test_db):
    directory_id, _ = library
    await client.post("/api/youtube/sync")

    assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 204
    async with test_db.execute("SELECT COUNT(*) FROM youtube_videos") as cursor:
        assert (await cursor.fetchone())[0] == 0

    listing = await _listing(client, directory_id)
    # Still linked, but nothing read of it until the channel connects again
    assert _youtube_by_name(listing)["Clip%3F uno.mp4"]["link"] == {
        "youtube_video_id": "yt-clip", "linked_by": "file_name", "title": None,
        "privacy_status": None, "publish_at": None, "sent": False, "pending": False,
    }
    assert listing["counts"]["youtube_linked"] == 2


async def _channel_listing(client, **params):
    response = await client.get("/api/youtube/channel-videos", params={"channel": CHANNEL_ID, **params})
    assert response.status_code == 200, response.text
    return response.json()


async def test_the_channel_view(client, library, channel, test_db):
    _, ids = library
    channel["uploads"] = [upload for upload in UPLOADS if upload["id"] != "yt-dos"] + [
        _upload("yt-dos", "Mi vídeo dos", "dos.mp4", privacy="private", publish_at="2030-06-01T17:00:00Z"),
        _upload("yt-luego", "Más adelante", "luego.mp4", privacy="private", publish_at="2030-01-01T10:00:00Z"),
        _upload("yt-borrador", "Borrador", "borrador.mp4", privacy="private"),
    ]
    await client.post("/api/youtube/sync")

    listing = await _channel_listing(client)
    assert listing["channel"]["title"] == "Example Channel"
    assert listing["counts"] == {
        "all": 7, "scheduled": 2, "public": 3, "private": 1, "in_folders": 2, "only_youtube": 5, "pending": 0,
    }
    # Coming out first, the soonest first
    assert [video["youtube_video_id"] for video in listing["videos"][:2]] == ["yt-luego", "yt-dos"]

    scheduled = await _channel_listing(client, filter="scheduled", skip=1, limit=1)
    assert scheduled["total"] == 2
    [dos] = scheduled["videos"]
    assert (dos["youtube_video_id"], dos["video"]["id"], dos["video"]["directory"]["name"]) == (
        "yt-dos", ids["DOS.mp4"], "videos",
    )

    # A channel video nobody has, whose title is the name of one local video never linked
    only_youtube = {video["youtube_video_id"]: video for video in (await _channel_listing(client, filter="only_youtube"))["videos"]}
    assert only_youtube["yt-frases"]["suggestion"] == {"id": ids["Frases de madre.mp4"], "filename": "Frases de madre.mp4"}
    assert only_youtube["yt-rep-a"]["suggestion"] is None

    # Searched without accents or case, counts included
    found = await _channel_listing(client, search="VIDEO")
    assert ([video["youtube_video_id"] for video in found["videos"]], found["counts"]["all"]) == (["yt-dos"], 1)
    # Only signs: looked for as typed, not as an empty search
    found = await _channel_listing(client, search="?")
    assert [video["youtube_video_id"] for video in found["videos"]] == ["yt-clip"]

    response = await client.get("/api/youtube/channel-videos", params={"channel": "UCgone"})
    assert response.status_code == 404


async def test_reading_the_channel_now(client, library, channel, test_db):
    await client.post("/api/youtube/sync")
    calls = len(channel["calls"])
    # Read a moment ago, but the owner asks to read it now
    response = await client.post("/api/youtube/sync", params={"force": "true"})
    assert response.status_code == 200, response.text
    assert len(channel["calls"]) == 2 * calls

    # Only the channel asked for: another one, never read, is not (the made-up
    # YouTube only answers this channel's uploads playlist)
    await test_db.execute(
        "INSERT INTO youtube_channels (channel_id, title, uploads_playlist_id, credentials) "
        "VALUES ('UCother', 'Otro', 'UUother', ?)",
        (CREDENTIALS,),
    )
    await test_db.commit()
    response = await client.post("/api/youtube/sync", params={"force": "true", "channel": CHANNEL_ID})
    assert response.status_code == 200, response.text
    assert len(channel["calls"]) == 3 * calls
    assert (await client.post("/api/youtube/sync", params={"channel": "UCgone"})).status_code == 404


async def test_sync_keeps_the_link_while_the_worker_finishes(client, library, channel, test_db):
    _, ids = library
    await client.post("/api/youtube/sync")
    video_id = ids["DOS.mp4"]
    await test_db.execute(
        "INSERT INTO youtube_uploads (video_id, channel_id, status, request, youtube_video_id) "
        "VALUES (?, ?, 'processing', '{}', 'yt-dos')", (video_id, CHANNEL_ID),
    )
    await test_db.commit()
    channel["uploads"] = [upload for upload in channel["uploads"] if upload["id"] != "yt-dos"]
    assert (await _sync_again(client, test_db))["unlinked"] == 0
    assert (await client.get(f"/api/youtube/videos/{video_id}")).json()["link"]["youtube_video_id"] == "yt-dos"


async def test_filename_matches_use_known_durations_and_repair_only_automatic_links(client, library, channel, test_db):
    _, ids = library
    await test_db.execute("UPDATE videos SET duration_seconds = 30 WHERE id = ?", (ids["DOS.mp4"],))
    await test_db.commit()
    # The old cache has a filename but no duration, so it initially links.
    await client.post("/api/youtube/sync")
    original = next(row for row in channel["uploads"] if row["id"] == "yt-dos")
    different = {**original, "fileDetails": {**original["fileDetails"], "durationMs": "2400000"}}
    channel["uploads"] = [different if row["id"] == "yt-dos" else row for row in channel["uploads"]]
    result = await _sync_again(client, test_db)
    assert (result["unlinked"], result["linked"]) == (1, 0)
    path = f"/api/youtube/videos/{ids['DOS.mp4']}"
    assert (await client.get(path)).json()["link"] is None
    assert (await client.put(f"/api/youtube/links/{ids['DOS.mp4']}", json={"youtube_video_id": "yt-dos"})).status_code == 204
    assert (await _sync_again(client, test_db))["unlinked"] == 0
    assert (await client.get(path)).json()["link"]["linked_by"] == "owner"


async def test_pending_thumbnail_survives_public_release_and_resync(client, library, channel, test_db):
    _, ids = library
    await client.post("/api/youtube/sync")
    video_id = ids["DOS.mp4"]
    job = await test_db.execute("INSERT INTO generation_jobs (video_id, status) VALUES (?, 'completed')", (video_id,))
    await test_db.execute("INSERT INTO thumbnails (job_id, image_index, filepath, created_at) "
                          "VALUES (?, 1, 'thumb.jpg', '2026-11-02 12:00:00')", (job.lastrowid,))
    await test_db.commit()
    path = f"/api/youtube/videos/{video_id}"
    assert (await client.get(path)).json()["link"]["pending"]
    original = next(row for row in channel["uploads"] if row["id"] == "yt-dos")
    released = {**original, "snippet": {**original["snippet"], "publishedAt": "2026-12-02T17:00:00Z"},
                "status": {"privacyStatus": "public"}}
    channel["uploads"] = [released if row["id"] == "yt-dos" else row for row in channel["uploads"]]
    await _sync_again(client, test_db)
    link = (await client.get(path)).json()["link"]
    assert link["pending"] and link["privacy_status"] == "public"


async def test_one_revoked_channel_does_not_block_a_healthy_one(client, library, channel, test_db, monkeypatch):
    from services.youtube_service import YouTubeAuthError

    await test_db.execute("INSERT INTO youtube_channels (channel_id, title, uploads_playlist_id, credentials) "
                          "VALUES ('UCgone', 'Revoked', 'UUgone', ?)", (CREDENTIALS,))
    await test_db.commit()
    original_execute = youtube_videos.execute

    async def execute(credentials, request):
        name, params = request(_YouTube())
        if name == "playlistItems" and params["playlistId"] == "UUgone":
            raise YouTubeAuthError("Permission revoked")
        return await original_execute(credentials, request)

    monkeypatch.setattr(youtube_videos, "execute", execute)
    response = await client.post("/api/youtube/sync")
    assert response.status_code == 200
    assert response.json() == {"changed": True, "linked": 2, "unlinked": 0, "errors": ["Revoked: Permission revoked"]}
    assert (await client.get("/api/youtube/channel-videos")).json()["total"] == len(UPLOADS)


async def test_migration_keeps_a_link_observed_before_public_release(client, library, channel, test_db):
    from database.db import _run_migrations

    await client.post("/api/youtube/sync")
    await test_db.execute("ALTER TABLE youtube_links DROP COLUMN uploaded_at")
    await test_db.execute("ALTER TABLE youtube_videos DROP COLUMN duration_seconds")
    await test_db.execute("UPDATE youtube_links SET linked_at = '2026-11-04 12:00:00' WHERE youtube_video_id = 'yt-dos'")
    await test_db.execute("UPDATE youtube_videos SET published_at = '2026-12-02T17:00:00Z' WHERE youtube_video_id = 'yt-dos'")
    await test_db.commit()
    await _run_migrations(test_db)
    async with test_db.execute("SELECT uploaded_at FROM youtube_links WHERE youtube_video_id = 'yt-dos'") as cursor:
        assert (await cursor.fetchone())[0] == "2026-11-04 12:00:00"


async def test_a_just_uploaded_video_survives_the_first_empty_read(client, library, channel, test_db):
    _, ids = library
    await client.post("/api/youtube/sync")
    await test_db.execute("UPDATE youtube_links SET linked_by = 'upload' WHERE youtube_video_id = 'yt-dos'")
    await test_db.commit()
    channel["uploads"] = [upload for upload in channel["uploads"] if upload["id"] != "yt-dos"]
    assert (await _sync_again(client, test_db))["unlinked"] == 0
    path = f"/api/youtube/videos/{ids['DOS.mp4']}"
    assert (await client.get(path)).json()["link"]["title"] == "Mi vídeo dos"
    await test_db.execute("UPDATE youtube_links SET linked_at = datetime('now', '-1 hour') WHERE youtube_video_id = 'yt-dos'")
    await test_db.commit()
    assert (await _sync_again(client, test_db))["unlinked"] == 1
