"""Uploading a local video to a channel: the form's options and defaults, the queued
task, the resumable upload in chunks, cancelling it, and what follows once YouTube
has the video (link, thumbnail, playlist).

YouTube is never called: a made-up channel answers. Modules that import utils are
imported inside the tests (utils rewraps stdout at import, which breaks pytest's capture).
"""

import asyncio
import io
import json

import httplib2
import pytest
from googleapiclient.errors import HttpError
from PIL import Image

CHANNEL_ID = "UCexampleChannel00000001"
CREDENTIALS = json.dumps({
    "token": "access", "refresh_token": "refresh", "client_id": "test-client", "client_secret": "test-secret",
    "token_uri": "https://oauth2.googleapis.com/token",
})
RELEASE = "2030-01-10T17:00:00Z"


def _google_refusal(reason: str) -> HttpError:
    content = json.dumps({"error": {"code": 400, "message": "Bad request", "errors": [{"reason": reason}]}})
    return HttpError(httplib2.Response({"status": 400}), content.encode())


class _Method:
    def __init__(self, resource, name):
        self.resource, self.name = resource, name

    def __call__(self, **params):
        return f"{self.resource}.{self.name}", params


class _YouTube:
    """What execute() gets: each call says its name and parameters."""

    def __getattr__(self, resource):
        names = ("list", "insert", "set", "update")
        return lambda: type(resource, (), {name: _Method(resource, name) for name in names})()


class _Progress:
    def __init__(self, sent):
        self.resumable_progress = sent


class _Insert:
    """The resumable videos.insert: two chunks of progress, then YouTube's video."""

    def __init__(self, state, params):
        self.state, self.params = state, params
        self.resumable_uri = None

    def next_chunk(self, num_retries=0):
        state = self.state
        state["chunks"] += 1
        if state["on_chunk"]:
            state["on_chunk"](state["chunks"])
        if state["fail"] == "videos.insert":
            raise _google_refusal("invalidCategoryId")
        self.resumable_uri = "https://upload.example/session"
        if state["chunks"] < 3:
            return _Progress(state["chunks"] * 4), None
        body = self.params["body"]
        return None, {
            "id": "yt-nuevo",
            "snippet": {**body["snippet"], "publishedAt": "2026-12-05T20:00:00Z",
                        "thumbnails": {"default": {"url": "https://i.example/nuevo.jpg"}}},
            "status": body["status"],
        }


@pytest.fixture
def youtube(monkeypatch):
    """The made-up channel: its answers, the calls made and a call to fail on purpose."""
    from services import youtube_publish, youtube_upload
    from services.youtube_service import YouTubeError

    state = {"calls": [], "fail": None, "chunks": 0, "on_chunk": None, "insert": None, "deleted": set()}

    state["processing"] = ["succeeded"]

    async def execute(credentials, request):
        name, params = request(_YouTube())
        state["calls"].append((name, params))
        if name == state["fail"]:
            raise YouTubeError("YouTube answered 403: Forbidden (forbidden)", "forbidden")
        if name == "videoCategories.list":
            assert (params["regionCode"], params["hl"]) == ("ES", "es")
            return {"items": [
                {"id": "22", "snippet": {"title": "Gente y blogs", "assignable": True}},
                {"id": "18", "snippet": {"title": "Cortos", "assignable": False}},
            ]}
        if name == "i18nLanguages.list":
            return {"items": [{"snippet": {"hl": "es", "name": "español"}}, {"snippet": {"hl": "ca", "name": "catalán"}}]}
        if name == "playlists.list":
            if params["pageToken"] is None:
                return {"items": [{"id": "PL1", "snippet": {"title": "Vlogs"}}], "nextPageToken": "next"}
            return {"items": [{"id": "PL2", "snippet": {"title": "Recetas"}}]}
        if name == "videos.list" and "processingDetails" in params["part"]:
            stages = state["processing"]
            stage = stages.pop(0) if len(stages) > 1 else stages[0]
            if stage == "not_visible":
                return {"items": []}
            return {"items": [{"processingDetails": {"processingStatus": stage},
                               "fileDetails": {"durationMs": state.get("duration_ms", "0")},
                               "status": {**state["insert"].params["body"]["status"], "uploadStatus": "uploaded"}}]}
        if name == "videos.update":
            return {"status": params["body"]["status"]}
        if name == "videos.list":
            return {"items": [{
                "id": video_id,
                "snippet": {"title": "Anterior", "categoryId": "22", "defaultAudioLanguage": "es-ES", "tags": ["vlog"]},
                "status": {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": False},
            } for video_id in params["id"].split(",") if video_id not in state["deleted"]]}
        if name == "thumbnails.set":
            state["thumbnail"] = params["media_body"].getbytes(0, params["media_body"].size())
            return {}
        assert name == "playlistItems.insert", name
        return {}

    class _Client:
        def videos(self):
            def insert(**params):
                state["insert"] = _Insert(state, params)
                return state["insert"]
            return type("Videos", (), {"insert": staticmethod(insert)})()

    monkeypatch.setattr(youtube_upload, "CHUNK_BYTES", 4)
    monkeypatch.setattr(youtube_upload, "execute", execute)
    monkeypatch.setattr(youtube_publish, "execute", execute)
    monkeypatch.setattr(youtube_upload, "client", lambda credentials: _Client())
    return state


@pytest.fixture
def queue(monkeypatch):
    """The arq queue: the uploads enqueued, or None to make enqueueing fail."""
    from api.routes import youtube as routes

    state = {"enqueued": [], "answer": "arq-job"}

    async def enqueue_upload(upload_id):
        state["enqueued"].append(upload_id)
        return state["answer"]

    monkeypatch.setattr(routes, "enqueue_upload", enqueue_upload)
    return state


@pytest.fixture
async def local(test_db, tmp_path):
    """A local video with a file and a thumbnail, another video, the connected channel and
    one of its uploads (the newest, which the defaults are suggested from). Returns ids."""
    import config

    folder = tmp_path / "videos"
    folder.mkdir()
    cursor = await test_db.execute("INSERT INTO directories (path, name) VALUES (?, 'videos')", (str(folder),))
    directory_id = cursor.lastrowid
    ids = {}
    for name in ("nuevo.mp4", "otro.mp4"):
        (folder / name).write_bytes(b"0123456789AB")
        cursor = await test_db.execute(
            "INSERT INTO videos (filename, filepath, status, directory_id) VALUES (?, ?, 'completed', ?)",
            (name, str(folder / name), directory_id),
        )
        ids[name] = cursor.lastrowid
        cursor = await test_db.execute("INSERT INTO generation_jobs (video_id, status) VALUES (?, 'completed')", (ids[name],))
        stored = f"{name}/thumbnails/thumbnail_p1_v1.png"
        path = config.OUTPUT_DIR / name / "thumbnails" / "thumbnail_p1_v1.png"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (1600, 1000), (40, 40, 200)).save(path)
        cursor = await test_db.execute(
            "INSERT INTO thumbnails (job_id, image_index, filepath) VALUES (?, 1, ?)", (cursor.lastrowid, stored)
        )
        ids[f"{name} thumbnail"] = cursor.lastrowid
    await test_db.execute(
        "INSERT INTO youtube_channels (channel_id, title, uploads_playlist_id, credentials) VALUES (?, ?, ?, ?)",
        (CHANNEL_ID, "Example Channel", "UUexampleChannel00000001", CREDENTIALS),
    )
    await test_db.execute(
        """
        INSERT INTO youtube_videos (youtube_video_id, channel_id, title, privacy_status, published_at)
        VALUES ('yt-anterior', ?, 'Anterior', 'unlisted', '2026-11-01T10:00:00Z')
        """,
        (CHANNEL_ID,),
    )
    await test_db.commit()
    return ids


def _upload(ids, **changes):
    return {
        "channel_id": CHANNEL_ID, "title": "Mi vídeo nuevo", "description": "Lo que pasa en él",
        "thumbnail_id": ids["nuevo.mp4 thumbnail"], "privacy": "private", "publish_at": RELEASE,
        "playlist_id": "PL2", "made_for_kids": False, "category_id": "22", "language": "es",
        "tags": ["vlog", "nuevo"], **changes,
    }


async def test_the_upload_form_offers_the_channel_and_its_defaults(client, local, youtube):
    response = await client.get(f"/api/youtube/channels/{CHANNEL_ID}/upload-options", params={"region": "ES", "language": "es"})
    assert response.status_code == 200, response.text
    options = response.json()
    assert options["categories"] == [{"id": "22", "title": "Gente y blogs"}]
    assert [language["id"] for language in options["languages"]] == ["ca", "es"]
    assert options["playlists"] == [{"id": "PL1", "title": "Vlogs"}, {"id": "PL2", "title": "Recetas"}]
    # Until the owner saves defaults, the newest upload suggests them (its language
    # es-ES as YouTube lists it, es)
    assert options["suggested"] is True
    assert options["defaults"] == {
        "privacy": "unlisted", "playlist_id": None, "language": "es", "made_for_kids": False,
        "category_id": "22", "tags": ["vlog"],
    }

    defaults = {**options["defaults"], "privacy": "private", "playlist_id": "PL1"}
    response = await client.put(f"/api/youtube/channels/{CHANNEL_ID}/upload-defaults", json=defaults)
    assert response.status_code == 204, response.text
    youtube["calls"].clear()
    options = (await client.get(f"/api/youtube/channels/{CHANNEL_ID}/upload-options",
                                params={"region": "ES", "language": "es"})).json()
    assert (options["suggested"], options["defaults"]) == (False, defaults)
    assert "videos.list" not in [name for name, _ in youtube["calls"]]

    # What the channel or YouTube no longer offers is left out, so the form shows what it sends
    stale = {**defaults, "playlist_id": "PLgone", "category_id": "18", "language": "ca-ES"}
    assert (await client.put(f"/api/youtube/channels/{CHANNEL_ID}/upload-defaults", json=stale)).status_code == 204
    options = (await client.get(f"/api/youtube/channels/{CHANNEL_ID}/upload-options",
                                params={"region": "ES", "language": "es"})).json()
    assert options["defaults"] == {**stale, "playlist_id": None, "category_id": None, "language": "ca"}

    response = await client.get("/api/youtube/channels/UCgone/upload-options", params={"region": "ES", "language": "es"})
    assert response.status_code == 409


async def test_defaults_come_from_the_newest_upload_still_on_youtube(client, local, youtube, test_db):
    await test_db.execute(
        """
        INSERT INTO youtube_videos (youtube_video_id, channel_id, title, privacy_status, published_at)
        VALUES ('yt-borrado', ?, 'Borrado', 'public', '2026-11-20T10:00:00Z')
        """,
        (CHANNEL_ID,),
    )
    await test_db.commit()
    params = {"region": "ES", "language": "es"}
    # Deleted on YouTube since the channel was last read
    youtube["deleted"] = {"yt-borrado"}
    options = (await client.get(f"/api/youtube/channels/{CHANNEL_ID}/upload-options", params=params)).json()
    assert (options["suggested"], options["defaults"]["privacy"]) == (True, "unlisted")

    # Nothing left to suggest them from
    youtube["deleted"] = {"yt-borrado", "yt-anterior"}
    options = (await client.get(f"/api/youtube/channels/{CHANNEL_ID}/upload-options", params=params)).json()
    assert (options["suggested"], options["defaults"]) == (False, {
        "privacy": "private", "playlist_id": None, "language": None, "made_for_kids": False,
        "category_id": None, "tags": [],
    })


async def test_an_upload_goes_in_chunks_and_ends_linked_with_its_thumbnail(client, local, youtube, queue, test_db):
    from services import youtube_upload

    video_id = local["nuevo.mp4"]
    response = await client.post(f"/api/youtube/videos/{video_id}/upload",
                                 json=_upload(local, publish_at="2030-01-10T18:00:00+01:00"))
    assert response.status_code == 200, response.text
    upload = response.json()
    assert (upload["status"], queue["enqueued"]) == ("pending", [upload["id"]])
    pending = (await client.get("/api/tasks/pending")).json()["tasks"]
    assert [(task["type"], task["id"], task["video_id"]) for task in pending] == [("upload", upload["id"], video_id)]
    # One upload of a video at a time, and none of a video that is on the channel already
    response = await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))
    assert response.status_code == 400
    assert "subiendo" in response.json()["detail"]

    progress = []

    def watch(chunk):
        # Between chunks the task stream sees how much has gone
        tasks = asyncio.run_coroutine_threadsafe(_active_tasks(test_db), loop).result()
        progress.append([(task["status"], task["bytes_sent"], task["bytes_total"]) for task in tasks])

    loop = asyncio.get_running_loop()
    youtube["on_chunk"] = watch
    await youtube_upload.run(test_db, upload["id"])

    assert progress == [[("uploading", 0, 12)], [("uploading", 4, 12)], [("uploading", 8, 12)]]
    insert = youtube["insert"].params
    assert insert["part"] == "snippet,status"
    assert insert["body"] == {
        "snippet": {"title": "Mi vídeo nuevo", "description": "Lo que pasa en él", "tags": ["vlog", "nuevo"],
                    "categoryId": "22", "defaultLanguage": "es", "defaultAudioLanguage": "es"},
        "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False},
    }
    assert [name for name, _ in youtube["calls"]] == ["videos.list", "thumbnails.set", "videos.update", "playlistItems.insert"]
    assert youtube["calls"][2][1]["body"]["status"]["publishAt"] == RELEASE
    assert insert["media_body"].resumable()
    with Image.open(io.BytesIO(youtube["thumbnail"])) as image:
        assert (image.format, image.size) == ("JPEG", (1280, 720))
    playlist = next(params for name, params in youtube["calls"] if name == "playlistItems.insert")
    assert playlist["body"]["snippet"] == {"playlistId": "PL2", "resourceId": {"kind": "youtube#video", "videoId": "yt-nuevo"}}

    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert (page["upload"]["status"], page["upload"]["youtube_video_id"], page["upload"]["bytes_sent"]) == (
        "completed", "yt-nuevo", 12,
    )
    link = page["link"]
    assert (link["youtube_video_id"], link["linked_by"], link["title"], link["publish_at"], link["sent"], link["pending"]) == (
        "yt-nuevo", "upload", "Mi vídeo nuevo", RELEASE, True, False,
    )
    assert [list(send["changes"]) for send in page["sends"]] == [["upload", "thumbnail"]]
    outcome = (await client.get(f"/api/tasks/upload/{upload['id']}/outcome")).json()
    assert outcome == {"status": "completed", "error_message": None}
    # Once YouTube has it, there is nothing to cancel
    assert (await client.post(f"/api/tasks/upload/{upload['id']}/cancel")).status_code == 400
    response = await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))
    assert response.status_code == 400
    assert "vinculado" in response.json()["detail"]


async def _active_tasks(db):
    from services.task_service import TaskService
    return [task for task in await TaskService(db).get_active_tasks() if task["type"] == "upload"]


async def test_cancelling_stops_the_upload_between_chunks(client, local, youtube, queue, test_db):
    from services import youtube_upload

    upload = (await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))).json()
    loop = asyncio.get_running_loop()
    while_stopping = []

    def cancel_on_first(chunk):
        if chunk == 1:
            from services.task_service import TaskService

            def now(coroutine):
                return asyncio.run_coroutine_threadsafe(coroutine, loop).result()

            assert now(TaskService(test_db).cancel_task("upload", upload["id"]))
            # Until the worker stops it, it holds its video: another upload of it is refused
            while_stopping.append([task["status"] for task in now(_active_tasks(test_db))])
            while_stopping.append(now(client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload",
                                                  json=_upload(local))).status_code)

    youtube["on_chunk"] = cancel_on_first
    await youtube_upload.run(test_db, upload["id"])

    assert youtube["chunks"] == 1
    assert while_stopping == [["stopping"], 400]
    page = (await client.get(f"/api/youtube/videos/{local['nuevo.mp4']}")).json()
    assert (page["upload"]["status"], page["link"], page["sends"]) == ("cancelled", None, [])
    assert (await client.get(f"/api/tasks/upload/{upload['id']}/outcome")).json()["status"] == "cancelled"
    assert [name for name, _ in youtube["calls"]] == []

    # A queued upload cancelled before the worker gets to it does nothing at all
    second = (await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))).json()
    assert (await client.post(f"/api/tasks/upload/{second['id']}/cancel")).status_code == 200
    youtube["chunks"] = 0
    await youtube_upload.run(test_db, second["id"])
    assert youtube["chunks"] == 0


async def test_a_cancellation_that_comes_with_the_last_chunk_is_too_late(client, local, youtube, queue, test_db):
    from services import youtube_upload
    from services.task_service import TaskService

    upload = (await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))).json()
    loop = asyncio.get_running_loop()
    youtube["on_chunk"] = lambda chunk: chunk == 3 and asyncio.run_coroutine_threadsafe(
        TaskService(test_db).cancel_task("upload", upload["id"]), loop).result()
    await youtube_upload.run(test_db, upload["id"])

    # YouTube has the video: it is uploaded and linked all the same
    page = (await client.get(f"/api/youtube/videos/{local['nuevo.mp4']}")).json()
    assert (page["upload"]["status"], page["link"]["youtube_video_id"]) == ("completed", "yt-nuevo")


@pytest.mark.parametrize("changes, status, reason", [
    ({"privacy": "public"}, 400, "privado"),
    ({"publish_at": "2020-01-01T10:00:00Z"}, 400, "ya ha pasado"),
    ({"title": "a <b>"}, 400, "título"),
    ({"thumbnail_id": "other"}, 400, "miniatura"),
    ({"channel_id": "UCgone"}, 409, "Ajustes"),
    ({"category_id": ""}, 422, None),
    ({"publish_at": "2030-01-10T18:00:00"}, 422, None),
])
async def test_what_cannot_be_uploaded_is_refused_before_queueing(client, local, youtube, queue, changes, status, reason):
    if changes.get("thumbnail_id") == "other":
        changes = {"thumbnail_id": local["otro.mp4 thumbnail"]}
    response = await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local, **changes))
    assert response.status_code == status, response.text
    if reason:
        assert reason.casefold() in response.json()["detail"].casefold()
    assert queue["enqueued"] == []


async def test_a_missing_file_or_a_queue_that_does_not_answer(client, local, youtube, queue, test_db, tmp_path):
    (tmp_path / "videos" / "otro.mp4").unlink()
    response = await client.post(f"/api/youtube/videos/{local['otro.mp4']}/upload",
                                 json=_upload(local, thumbnail_id=None))
    assert response.status_code == 400
    assert "otro.mp4" in response.json()["detail"]

    queue["answer"] = None
    response = await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))
    assert response.status_code == 503
    # Nothing is left waiting for a worker that will never get it
    assert (await client.get("/api/tasks/pending")).json()["tasks"] == []
    async with test_db.execute("SELECT COUNT(*) FROM youtube_uploads") as cursor:
        assert (await cursor.fetchone())[0] == 0


async def test_failures_say_whether_youtube_got_the_video(client, local, youtube, queue, test_db):
    from services import youtube_upload
    from services.youtube_service import YouTubeError

    video_id = local["nuevo.mp4"]
    youtube["fail"] = "videos.insert"
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))).json()
    with pytest.raises(YouTubeError):
        await youtube_upload.run(test_db, upload["id"])
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert (page["upload"]["status"], page["link"]) == ("error", None)
    assert "invalidCategoryId" in page["upload"]["error_message"]

    # The thumbnail fails after YouTube has the video: it stays linked, and the error says so
    youtube.update(fail="thumbnails.set", chunks=0)
    await test_db.execute("UPDATE thumbnails SET created_at = '2026-01-01 10:00:00' WHERE id = ?",
                          (local["nuevo.mp4 thumbnail"],))
    await test_db.commit()
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))).json()
    await youtube_upload.run(test_db, upload["id"])
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert page["upload"]["status"] == "error"
    assert page["upload"]["error_message"].startswith("Uploaded and linked, but the thumbnail was not set: ")
    assert page["link"]["youtube_video_id"] == "yt-nuevo"
    assert [list(send["changes"]) for send in page["sends"]] == [["upload"]]
    assert page["link"]["privacy_status"] == "private" and page["link"]["publish_at"] is None
    assert page["link"]["pending"]  # The explicitly selected thumbnail predates the upload and failed.
    assert "videos.update" not in [name for name, _ in youtube["calls"]]
    # The playlist was still added
    assert "playlistItems.insert" in [name for name, _ in youtube["calls"]]


async def test_a_stopped_worker_leaves_its_uploads_in_error(test_db, local):
    from services.task_service import release_interrupted_tasks

    for status, youtube_video_id in (
        ("uploading", None), ("processing", "yt-medio"), ("stopping", None), ("pending", None),
    ):
        await test_db.execute(
            "INSERT INTO youtube_uploads (video_id, channel_id, status, request, youtube_video_id) VALUES (?, ?, ?, '{}', ?)",
            (local["nuevo.mp4"], CHANNEL_ID, status, youtube_video_id),
        )
    await test_db.commit()

    assert (await release_interrupted_tasks(test_db))["uploads"] == 3
    async with test_db.execute("SELECT status, error_message FROM youtube_uploads ORDER BY id") as cursor:
        rows = await cursor.fetchall()
    # One that was stopping is cancelled, as it would have been
    assert [row[0] for row in rows] == ["error", "error", "cancelled", "pending"]
    assert rows[2][1] is None
    assert "before the final chunk" in rows[0][1]
    assert "it is linked" in rows[1][1]


async def test_lost_final_response_requires_checking_the_previous_attempt(client, local, youtube, queue, test_db):
    from services import youtube_upload
    from services.youtube_service import YouTubeError

    path = f"/api/youtube/videos/{local['nuevo.mp4']}/upload"
    upload = (await client.post(path, json=_upload(local))).json()

    def lose_response(chunk):
        if chunk == 3:
            raise OSError("connection lost")

    youtube["on_chunk"] = lose_response
    with pytest.raises(YouTubeError):
        await youtube_upload.run(test_db, upload["id"])
    result = await youtube_upload.get(test_db, upload["id"])
    assert result["needs_verification"] and "YouTube Studio" in result["error_message"]
    assert (await client.post(path, json=_upload(local))).status_code == 400
    # A cancelled queued attempt from an older version must not hide the missing response.
    await test_db.execute(
        "INSERT INTO youtube_uploads (video_id, channel_id, status, request) VALUES (?, ?, 'cancelled', '{}')",
        (upload["video_id"], CHANNEL_ID),
    )
    await test_db.commit()
    page = (await client.get(f"/api/youtube/videos/{upload['video_id']}")).json()
    assert page["upload"]["status"] == "cancelled"
    assert [attempt["id"] for attempt in page["unverified_uploads"]] == [upload["id"]]
    assert (await client.post(path, json=_upload(local))).status_code == 400
    assert (await client.post(path, json=_upload(local, checked_upload_ids=[upload["id"] + 1]))).status_code == 400
    assert (await client.post(path, json=_upload(local, checked_upload_ids=[upload["id"]]))).status_code == 200
    assert not await youtube_upload.unverified(test_db, upload["video_id"])


async def test_worker_interruption_during_final_chunk_keeps_returned_id(client, local, youtube, queue, test_db):
    import threading
    from services import youtube_upload

    upload = (await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))).json()
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def pause(chunk):
        if chunk == 3:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)

    youtube["on_chunk"] = pause
    task = asyncio.create_task(youtube_upload.run(test_db, upload["id"]))
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await youtube_upload.interrupted(test_db, upload["id"])
    result = await youtube_upload.get(test_db, upload["id"])
    assert result["youtube_video_id"] == "yt-nuevo" and not result["needs_verification"]
    assert (await client.get(f"/api/youtube/videos/{upload['video_id']}")).json()["link"]["youtube_video_id"] == "yt-nuevo"


async def test_migration_protects_previous_ambiguous_attempts(test_db, local):
    from database.db import _run_migrations
    from services import youtube_upload

    await test_db.execute("ALTER TABLE youtube_uploads DROP COLUMN final_chunk_pending")
    attempts = []
    for status, size in (("error", 12), ("cancelled", 12), ("stopping", 12), ("error", 32 * 1024 * 1024)):
        cursor = await test_db.execute(
            "INSERT INTO youtube_uploads (video_id, channel_id, status, request, bytes_total) VALUES (?, ?, ?, '{}', ?)",
            (local["nuevo.mp4"], CHANNEL_ID, status, size),
        )
        attempts.append(cursor.lastrowid)
    await test_db.commit()
    await _run_migrations(test_db)
    await youtube_upload.interrupted(test_db, attempts[2])
    results = [await youtube_upload.get(test_db, attempt) for attempt in attempts]
    assert [row["needs_verification"] for row in results] == [True, True, True, False]
    assert all("YouTube Studio" in row["error_message"] for row in results[:3])


@pytest.mark.parametrize("status", ["pending", "uploading", "stopping", "processing"])
async def test_active_upload_holds_its_source_link_and_channel(client, local, youtube, queue, test_db, status):
    from services import youtube_videos

    video_id = local["nuevo.mp4"]
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))).json()
    await test_db.execute("UPDATE youtube_uploads SET status = ? WHERE id = ?", (status, upload["id"]))
    await test_db.execute("UPDATE youtube_videos SET file_name = 'nuevo.mp4' WHERE youtube_video_id = 'yt-anterior'")
    await test_db.commit()
    assert await youtube_videos._link_by_file_name(test_db) == 0
    await test_db.commit()
    assert (await client.put(f"/api/youtube/links/{video_id}", json={"youtube_video_id": "yt-anterior"})).status_code == 409
    assert (await client.delete(f"/api/youtube/links/{video_id}")).status_code == 409
    assert (await client.delete(f"/api/videos/{video_id}")).status_code == 409
    assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 409
    assert (await client.get(f"/api/youtube/videos/{video_id}")).json()["upload"]["status"] == status


async def test_an_old_queued_upload_with_a_new_link_stops_before_transfer(client, local, youtube, queue, test_db):
    from services import youtube_upload

    video_id = local["nuevo.mp4"]
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local))).json()
    await test_db.execute("INSERT INTO youtube_links (video_id, channel_id, youtube_video_id, linked_by) "
                          "VALUES (?, ?, 'yt-anterior', 'owner')", (video_id, CHANNEL_ID))
    await test_db.commit()
    with pytest.raises(youtube_upload.UploadRefused):
        await youtube_upload.run(test_db, upload["id"])
    assert youtube["chunks"] == 0
    assert (await client.get(f"/api/youtube/videos/{video_id}")).json()["link"]["youtube_video_id"] == "yt-anterior"


async def test_public_upload_waits_for_processing_and_thumbnail(client, local, youtube, queue, test_db, monkeypatch):
    from unittest.mock import AsyncMock
    from services import youtube_upload

    sleep = AsyncMock()
    monkeypatch.setattr(youtube_upload.asyncio, "sleep", sleep)
    youtube["processing"] = ["not_visible", None, "processing", "succeeded"]
    video_id = local["nuevo.mp4"]
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload",
                                json=_upload(local, privacy="public", publish_at=None))).json()
    await youtube_upload.run(test_db, upload["id"])
    assert youtube["insert"].params["body"]["status"]["privacyStatus"] == "private"
    assert [name for name, _ in youtube["calls"]] == ["videos.list"] * 4 + [
        "thumbnails.set", "videos.update", "playlistItems.insert",
    ]
    assert sleep.await_count == 3
    assert "uploadStatus" not in youtube["calls"][-2][1]["body"]["status"]
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert page["link"]["privacy_status"] == page["sends"][0]["changes"]["upload"]["privacy"] == "public"


@pytest.mark.parametrize("advance_during_transfer", [False, True])
async def test_queued_release_that_expires_never_goes_public(client, local, youtube, queue, test_db,
                                                           monkeypatch, advance_during_transfer):
    from datetime import datetime, timezone
    from services import youtube_publish, youtube_upload

    video_id = local["nuevo.mp4"]
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload", json=_upload(local, thumbnail_id=None))).json()

    class AfterRelease(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2030, 1, 11, tzinfo=timezone.utc)

    if advance_during_transfer:
        youtube["on_chunk"] = lambda num: num == 3 and monkeypatch.setattr(youtube_publish, "datetime", AfterRelease)
        await youtube_upload.run(test_db, upload["id"])
        assert youtube["insert"].params["body"]["status"]["privacyStatus"] == "private"
        assert (await client.get(f"/api/youtube/videos/{video_id}")).json()["link"]["publish_at"] is None
    else:
        monkeypatch.setattr(youtube_publish, "datetime", AfterRelease)
        with pytest.raises(youtube_publish.SendRefused):
            await youtube_upload.run(test_db, upload["id"])
        assert youtube["chunks"] == 0
    assert (await youtube_upload.get(test_db, upload["id"]))["status"] == "error"
    assert "videos.update" not in [name for name, _ in youtube["calls"]]


async def test_a_stalled_final_chunk_cannot_block_worker_shutdown(client, local, youtube, queue, test_db, monkeypatch):
    import threading
    from services import youtube_upload

    monkeypatch.setattr(youtube_upload, "FINAL_RESPONSE_GRACE_SECONDS", 0.02)
    upload = (await client.post(f"/api/youtube/videos/{local['nuevo.mp4']}/upload", json=_upload(local))).json()
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def stall(chunk):
        if chunk == 3:
            loop.call_soon_threadsafe(entered.set)
            release.wait(3)

    youtube["on_chunk"] = stall
    task = asyncio.create_task(youtube_upload.run(test_db, upload["id"]))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        await youtube_upload.interrupted(test_db, upload["id"])
        assert (await youtube_upload.get(test_db, upload["id"]))["needs_verification"]
    finally:
        release.set()


async def test_a_known_long_video_can_set_its_thumbnail_while_processing(client, local, youtube, queue, test_db):
    from services import youtube_upload

    youtube.update(processing=["processing"], duration_ms="7200000")
    video_id = local["nuevo.mp4"]
    upload = (await client.post(f"/api/youtube/videos/{video_id}/upload",
                                json=_upload(local, privacy="unlisted", publish_at=None))).json()
    await youtube_upload.run(test_db, upload["id"])
    assert [name for name, _ in youtube["calls"]] == ["videos.list", "thumbnails.set", "playlistItems.insert"]
    assert (await youtube_upload.get(test_db, upload["id"]))["status"] == "completed"
