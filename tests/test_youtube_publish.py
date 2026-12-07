"""Sending titles, descriptions, thumbnails and release changes to a linked channel video.

YouTube is never called: videos.list, videos.update and thumbnails.set are
answered from a made-up channel video. Modules that import utils are imported
inside the tests (utils rewraps stdout at import, which breaks pytest's capture).
"""

import io
import json

import pytest
from PIL import Image

CHANNEL_ID = "UCexampleChannel00000001"
CREDENTIALS = json.dumps({
    "token": "access", "refresh_token": "refresh", "client_id": "test-client", "client_secret": "test-secret",
    "token_uri": "https://oauth2.googleapis.com/token",
})
UPLOADED = "2026-11-01T10:00:00Z"
RELEASE = "2030-01-10T17:00:00Z"


def _channel_video():
    return {
        "id": "yt-dos",
        "snippet": {
            "title": "Mi vídeo dos", "description": "Descripción de antes", "tags": ["uno", "dos"],
            "categoryId": "22", "defaultLanguage": "es", "channelTitle": "Example Channel", "publishedAt": UPLOADED,
            "thumbnails": {"default": {"url": "https://i.example/dos-small.jpg"}, "maxres": {"url": "https://i.example/dos.jpg"}},
        },
        "status": {"privacyStatus": "private", "publishAt": RELEASE, "embeddable": True},
    }


class _Method:
    def __init__(self, resource, name):
        self.resource, self.name = resource, name

    def __call__(self, **params):
        return f"{self.resource}.{self.name}", params


class _YouTube:
    def videos(self):
        return type("Videos", (), {"list": _Method("videos", "list"), "update": _Method("videos", "update")})()

    def thumbnails(self):
        return type("Thumbnails", (), {"set": _Method("thumbnails", "set")})()


@pytest.fixture
def youtube(monkeypatch):
    """The channel video as YouTube has it, the calls made, and a call to fail on purpose."""
    from services import youtube_publish
    from services.youtube_service import YouTubeError

    state = {"video": _channel_video(), "calls": [], "fail": None}

    async def execute(credentials, request):
        name, params = request(_YouTube())
        state["calls"].append((name, params))
        if name == state["fail"]:
            raise YouTubeError("Google said no", "forbidden")
        if name == "videos.list":
            assert params["id"] == "yt-dos"
            assert params["part"] in ("snippet,status", "snippet,status,processingDetails,fileDetails")
            item = json.loads(json.dumps(state["video"]))
            if "processingDetails" in params["part"]:
                item["processingDetails"] = {"processingStatus": state.get("processing", "succeeded")}
            return {"items": [item]}
        if name == "videos.update":
            for part in params["part"].split(","):
                state["video"][part] = params["body"][part]
            return state["video"]
        assert name == "thumbnails.set"
        state["thumbnail"] = params["media_body"].getbytes(0, params["media_body"].size())
        return {}

    monkeypatch.setattr(youtube_publish, "execute", execute)
    return state


@pytest.fixture
async def linked(test_db):
    """A local video linked to the channel video, with a thumbnail made after it was uploaded,
    and another local video with a thumbnail of its own. Returns their ids."""
    import config

    cursor = await test_db.execute("INSERT INTO directories (path, name) VALUES ('/videos', 'videos')")
    directory_id = cursor.lastrowid
    ids = {}
    for name in ("dos.mp4", "otro.mp4"):
        cursor = await test_db.execute(
            "INSERT INTO videos (filename, filepath, status, directory_id) VALUES (?, ?, 'completed', ?)",
            (name, f"/videos/{name}", directory_id),
        )
        ids[name] = cursor.lastrowid
        cursor = await test_db.execute(
            "INSERT INTO generation_jobs (video_id, status) VALUES (?, 'completed')", (ids[name],)
        )
        stored = f"{name}/thumbnails/thumbnail_p1_v1.png"
        path = config.OUTPUT_DIR / name / "thumbnails" / "thumbnail_p1_v1.png"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (1600, 1000), (200, 40, 40)).save(path)
        cursor = await test_db.execute(
            "INSERT INTO thumbnails (job_id, image_index, filepath, created_at) VALUES (?, 1, ?, '2026-11-02 09:00:00')",
            (cursor.lastrowid, stored),
        )
        ids[f"{name} thumbnail"] = cursor.lastrowid
    await test_db.execute(
        "INSERT INTO youtube_channels (channel_id, title, uploads_playlist_id, credentials) VALUES (?, ?, ?, ?)",
        (CHANNEL_ID, "Example Channel", "UUexampleChannel00000001", CREDENTIALS),
    )
    await test_db.execute(
        """
        INSERT INTO youtube_videos (youtube_video_id, channel_id, title, privacy_status, publish_at, published_at, file_name)
        VALUES ('yt-dos', ?, 'Mi vídeo dos', 'private', ?, ?, 'dos.mp4')
        """,
        (CHANNEL_ID, RELEASE, UPLOADED),
    )
    await test_db.execute(
        "INSERT INTO youtube_links (video_id, channel_id, youtube_video_id, linked_by) VALUES (?, ?, 'yt-dos', 'file_name')",
        (ids["dos.mp4"], CHANNEL_ID),
    )
    await test_db.commit()
    return directory_id, ids


async def _link_in_library(client, directory_id, filter_name="all"):
    response = await client.get(f"/api/directories/{directory_id}/videos", params={"status": filter_name})
    assert response.status_code == 200, response.text
    listing = response.json()
    return {video["filename"]: video["youtube"] for video in listing["videos"]}, listing["counts"]


async def test_sending_changes_only_what_the_owner_chose(client, linked, youtube):
    directory_id, ids = linked
    video_id = ids["dos.mp4"]

    youtube_state, counts = await _link_in_library(client, directory_id)
    # A thumbnail made after the upload has not reached YouTube yet
    assert youtube_state["dos.mp4"]["link"]["pending"] is True
    assert youtube_state["dos.mp4"]["link"]["sent"] is False
    assert counts["youtube_pending"] == 1
    pending, _ = await _link_in_library(client, directory_id, "youtube_pending")
    assert list(pending) == ["dos.mp4"]

    response = await client.get(f"/api/youtube/videos/{video_id}/current")
    assert response.status_code == 200, response.text
    current = response.json()
    assert (current["title"], current["description"], current["tag_count"]) == ("Mi vídeo dos", "Descripción de antes", 2)
    assert (current["privacy_status"], current["publish_at"]) == ("private", RELEASE)
    assert current["thumbnail_url"] == "https://i.example/dos.jpg"

    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={
        "youtube_video_id": "yt-dos",
        "title": "Título nuevo", "description": "Descripción de antes",
        "thumbnail_id": ids["dos.mp4 thumbnail"], "schedule": "at", "publish_at": "2030-02-01T18:30:00+01:00",
    })
    assert response.status_code == 200, response.text
    sent = response.json()
    # The description was already that one: not a change
    assert sent["changes"] == {
        "title": {"before": "Mi vídeo dos", "after": "Título nuevo"},
        "schedule": {
            "before": {"privacy_status": "private", "publish_at": RELEASE},
            "after": {"privacy_status": "private", "publish_at": "2030-02-01T17:30:00Z"},
        },
        "thumbnail": {"thumbnail_id": ids["dos.mp4 thumbnail"]},
    }

    update = next(params for name, params in youtube["calls"] if name == "videos.update")
    assert update["part"] == "snippet,status"
    # videos.update replaces whole parts: what the owner did not change goes back as it was
    snippet, status = update["body"]["snippet"], update["body"]["status"]
    assert (snippet["tags"], snippet["categoryId"], snippet["defaultLanguage"]) == (["uno", "dos"], "22", "es")
    assert status["embeddable"] is True
    assert "publishedAt" not in snippet and "channelTitle" not in snippet
    with Image.open(io.BytesIO(youtube["thumbnail"])) as image:
        assert (image.format, image.size) == ("JPEG", (1280, 720))

    youtube_state, counts = await _link_in_library(client, directory_id)
    link = youtube_state["dos.mp4"]["link"]
    assert (link["title"], link["publish_at"], link["sent"], link["pending"]) == (
        "Título nuevo", "2030-02-01T17:30:00Z", True, False,
    )
    assert counts["youtube_pending"] == 0

    response = await client.get(f"/api/youtube/videos/{video_id}")
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["link"]["youtube_video_id"] == "yt-dos"
    assert [send["changes"] for send in page["sends"]] == [sent["changes"]]


async def test_publishing_now_and_only_the_thumbnail(client, linked, youtube):
    _, ids = linked
    video_id = ids["dos.mp4"]

    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "schedule": "now"})
    assert response.status_code == 200, response.text
    assert response.json()["changes"]["schedule"]["after"] == {"privacy_status": "public", "publish_at": None}
    assert youtube["video"]["status"] == {"privacyStatus": "public", "embeddable": True}

    youtube["calls"].clear()
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "thumbnail_id": ids["dos.mp4 thumbnail"]})
    assert response.status_code == 200, response.text
    assert [name for name, _ in youtube["calls"]] == ["videos.list", "thumbnails.set"]


@pytest.mark.parametrize("body, reason", [
    ({"title": "x" * 101}, "101"),
    ({"title": "  "}, "vacío"),
    ({"description": "a <b> c"}, "descripción"),
    ({"description": "ñ" * 2501}, "5000"),
    ({"title": "Mi vídeo dos"}, "Nada"),
    ({"schedule": "at"}, "Falta la fecha"),
    ({"schedule": "at", "publish_at": "2020-01-01T10:00:00Z"}, "ya ha pasado"),
])
async def test_what_cannot_be_sent_is_refused_before_changing_anything(client, linked, youtube, body, reason):
    _, ids = linked
    response = await client.post(f"/api/youtube/videos/{ids['dos.mp4']}/send", json={"youtube_video_id": "yt-dos", **body})
    assert response.status_code == 400, response.text
    assert reason.casefold() in response.json()["detail"].casefold()
    assert [name for name, _ in youtube["calls"] if name != "videos.list"] == []


async def test_refusals_that_depend_on_the_video(client, linked, youtube):
    _, ids = linked
    video_id = ids["dos.mp4"]

    # A thumbnail of another video
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "thumbnail_id": ids["otro.mp4 thumbnail"]})
    assert response.status_code == 400
    # A date without its time zone is not a date
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "schedule": "at", "publish_at": "2030-02-01T18:30:00"})
    assert response.status_code == 422

    youtube["video"]["status"] = {"privacyStatus": "public"}
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "schedule": "private"})
    assert response.status_code == 400
    assert "privado" in response.json()["detail"]

    assert (await client.post(f"/api/youtube/videos/{ids['otro.mp4']}/send", json={"youtube_video_id": "yt-dos", "title": "Otro"})).status_code == 404
    assert (await client.get(f"/api/youtube/videos/{ids['otro.mp4']}/current")).status_code == 404
    assert [name for name, _ in youtube["calls"] if name != "videos.list"] == []


async def test_a_send_that_fails_half_way_says_what_got_through(client, linked, youtube, test_db):
    _, ids = linked
    video_id = ids["dos.mp4"]
    youtube["fail"] = "thumbnails.set"

    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={
        "youtube_video_id": "yt-dos",
        "title": "Título nuevo", "thumbnail_id": ids["dos.mp4 thumbnail"],
    })
    assert response.status_code == 502
    assert response.json()["detail"] == "Google said no (en YouTube ya había cambiado: título)"
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert [list(send["changes"]) for send in page["sends"]] == [["title"]]
    # The new thumbnail did not get there: still to send
    assert (page["link"]["sent"], page["link"]["pending"]) == (True, True)

    # Nothing got through: nothing is logged
    youtube["fail"] = "videos.update"
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "title": "Otro título"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Google said no"
    assert len((await client.get(f"/api/youtube/videos/{video_id}")).json()["sends"]) == 1


async def test_without_the_channel_nothing_is_sent(client, linked, youtube):
    _, ids = linked
    video_id = ids["dos.mp4"]
    assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 204

    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={"youtube_video_id": "yt-dos", "title": "Título nuevo"})
    assert response.status_code == 409
    assert "Ajustes" in response.json()["detail"]
    assert youtube["calls"] == []
    # Still linked; whether it has new thumbnails needs the channel's upload time
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert (page["link"]["youtube_video_id"], page["link"]["pending"]) == ("yt-dos", False)


async def test_the_channel_videos_with_their_local_video(client, linked, youtube):
    directory_id, ids = linked
    response = await client.get("/api/youtube/channel-videos")
    assert response.status_code == 200, response.text
    listing = response.json()
    assert listing["channel"] is None
    assert listing["videos"] == [{
        "youtube_video_id": "yt-dos", "channel_id": CHANNEL_ID, "title": "Mi vídeo dos", "privacy_status": "private",
        "publish_at": RELEASE, "published_at": UPLOADED, "thumbnail_url": None,
        "video": {
            "id": ids["dos.mp4"], "filename": "dos.mp4", "status": "completed", "duration_seconds": None,
            "thumbnail_count": 1, "sent": False, "pending": True,
            "directory": {"id": directory_id, "name": "videos", "path": "/videos"},
        },
        "suggestion": None,
    }]
    # What a local video can be linked to: the channel videos nobody has
    response = await client.get("/api/youtube/channel-videos", params={"filter": "only_youtube"})
    assert (response.json()["videos"], response.json()["counts"]["in_folders"]) == ([], 1)


async def test_send_refuses_a_changed_preview_target(client, linked, youtube, test_db):
    _, ids = linked
    video_id = ids["dos.mp4"]
    current = (await client.get(f"/api/youtube/videos/{video_id}/current")).json()
    await test_db.execute("UPDATE youtube_links SET youtube_video_id = 'replacement' WHERE video_id = ?", (video_id,))
    await test_db.commit()
    youtube["calls"].clear()
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={
        "youtube_video_id": current["youtube_video_id"], "schedule": "now",
    })
    assert response.status_code == 409
    assert youtube["calls"] == []


@pytest.mark.parametrize("failed, calls, logged", [
    ("thumbnails.set", ["videos.list", "thumbnails.set"], []),
    ("videos.update", ["videos.list", "thumbnails.set", "videos.update"], [["thumbnail"]]),
])
async def test_publication_waits_for_the_selected_thumbnail(client, linked, youtube, failed, calls, logged):
    _, ids = linked
    video_id = ids["dos.mp4"]
    youtube["fail"] = failed
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={
        "youtube_video_id": "yt-dos", "schedule": "now", "thumbnail_id": ids["dos.mp4 thumbnail"],
    })
    assert response.status_code == 502
    assert [name for name, _ in youtube["calls"]] == calls
    page = (await client.get(f"/api/youtube/videos/{video_id}")).json()
    assert [list(send["changes"]) for send in page["sends"]] == logged
    assert page["link"]["privacy_status"] == youtube["video"]["status"]["privacyStatus"] == "private"


async def test_linked_short_still_processing_keeps_its_visibility(client, linked, youtube):
    _, ids = linked
    video_id = ids["dos.mp4"]
    youtube["processing"] = "processing"
    response = await client.post(f"/api/youtube/videos/{video_id}/send", json={
        "youtube_video_id": "yt-dos", "schedule": "now", "thumbnail_id": ids["dos.mp4 thumbnail"],
    })
    assert response.status_code == 400 and "procesando" in response.json()["detail"]
    assert [name for name, _ in youtube["calls"]] == ["videos.list"]
    assert youtube["video"]["status"]["privacyStatus"] == "private"


@pytest.mark.parametrize("processing", [None, "terminated"])
async def test_processed_video_still_accepts_a_thumbnail_after_processing_details_expire(client, linked, youtube, processing):
    _, ids = linked
    youtube["processing"] = processing
    youtube["video"]["status"]["uploadStatus"] = "processed"
    response = await client.post(f"/api/youtube/videos/{ids['dos.mp4']}/send", json={
        "youtube_video_id": "yt-dos", "thumbnail_id": ids["dos.mp4 thumbnail"],
    })
    assert response.status_code == 200, response.text
    assert [name for name, _ in youtube["calls"]] == ["videos.list", "thumbnails.set"]
