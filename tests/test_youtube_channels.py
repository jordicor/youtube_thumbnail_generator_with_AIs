"""YouTube channels: connecting one through Google's OAuth, checking, disconnecting.

Google is never called: the OAuth token exchange and the YouTube API answers
are replaced, and the OAuth client file is a temporary one.
"""

import json
from urllib.parse import parse_qs, urlsplit

import httplib2
import pytest
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.errors import HttpError
from httpx import ASGITransport, AsyncClient

from services import youtube_service
from services.youtube_service import SCOPES, YouTubeAuthError, YouTubeError

CHANNEL_ID = "UCexampleChannel00000001"


def _channel_answer(subscribers="1234", hidden=False, title="Example Channel"):
    statistics = {"videoCount": "56", "hiddenSubscriberCount": hidden}
    if not hidden:
        statistics["subscriberCount"] = subscribers
    return {"items": [{
        "id": CHANNEL_ID,
        "snippet": {
            "title": title,
            "customUrl": "@examplechannel",
            "thumbnails": {"default": {"url": "https://yt3.example/88.jpg"}, "medium": {"url": "https://yt3.example/240.jpg"}},
        },
        "contentDetails": {"relatedPlaylists": {"uploads": "UUexampleChannel00000001"}},
        "statistics": statistics,
        "status": {"longUploadsStatus": "allowed"},
    }]}


@pytest.fixture
def client_file(tmp_path, monkeypatch):
    path = tmp_path / "client.json"
    path.write_text(json.dumps({"installed": {
        "client_id": "test-client.apps.googleusercontent.com",
        "client_secret": "test-secret",
        "project_id": "test-project",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"],
    }}), encoding="utf-8")
    monkeypatch.setattr(youtube_service, "YOUTUBE_CLIENT_SECRETS_FILE", path)
    youtube_service._pending.clear()
    return path


@pytest.fixture
def google(monkeypatch):
    """Google's token exchange and YouTube's answers; `answers` is what channels.list returns."""
    state = {"answers": [_channel_answer()], "calls": 0, "refresh_token": "refresh-1"}

    def fetch_token(self, **kwargs):
        assert kwargs == {"code": "the-code"}

    monkeypatch.setattr(Flow, "fetch_token", fetch_token)
    monkeypatch.setattr(Flow, "credentials", property(lambda self: Credentials(
        token="access", refresh_token=state["refresh_token"], client_id="test-client.apps.googleusercontent.com",
        client_secret="test-secret", token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES,
    )))

    async def execute(credentials, request):
        state["calls"] += 1
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(youtube_service, "execute", execute)
    return state


async def _connect(client):
    response = await client.get("/youtube/connect")
    assert response.status_code == 303
    location = urlsplit(response.headers["location"])
    query = parse_qs(location.query)
    assert location.netloc == "accounts.google.com"
    assert query["redirect_uri"] == ["http://localhost/youtube/oauth"]
    assert query["access_type"] == ["offline"]
    assert query["scope"] == [" ".join(SCOPES)]
    assert query["code_challenge_method"] == ["S256"]
    return query["state"][0]


async def test_without_client_file_nothing_connects(client, tmp_path, monkeypatch):
    monkeypatch.setattr(youtube_service, "YOUTUBE_CLIENT_SECRETS_FILE", tmp_path / "missing.json")

    status = (await client.get("/api/youtube")).json()
    assert status == {"configured": False, "client_file": str(tmp_path / "missing.json"), "channels": []}

    response = await client.get("/youtube/connect")
    assert response.status_code == 400
    assert "missing.json" in response.text


async def test_connecting_needs_this_computer(app, client_file):
    # Google only answers installed apps on a loopback address
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://192.168.50.10:8057") as lan:
        response = await lan.get("/youtube/connect")
    assert response.status_code == 400
    assert "http://localhost:8057/" in response.text
    assert youtube_service._pending == {}


async def test_connecting_stores_the_channel_and_keeps_its_credentials_private(client, client_file, google, test_db):
    state = await _connect(client)

    response = await client.get("/youtube/oauth", params={"state": state, "code": "the-code"})
    assert response.status_code == 200
    assert "Example Channel" in response.text

    status = (await client.get("/api/youtube")).json()
    assert status["configured"] is True
    [channel] = status["channels"]
    assert channel["channel_id"] == CHANNEL_ID
    assert channel["title"] == "Example Channel"
    assert channel["handle"] == "@examplechannel"
    assert channel["thumbnail_url"] == "https://yt3.example/240.jpg"
    assert channel["subscriber_count"] == 1234
    assert channel["video_count"] == 56
    assert channel["long_uploads_status"] == "allowed"
    assert "credentials" not in channel and "refresh-1" not in json.dumps(status)

    async with test_db.execute("SELECT credentials, uploads_playlist_id FROM youtube_channels") as cursor:
        credentials, uploads = await cursor.fetchone()
    assert json.loads(credentials)["refresh_token"] == "refresh-1"
    assert uploads == "UUexampleChannel00000001"

    # Google's answer is used once
    response = await client.get("/youtube/oauth", params={"state": state, "code": "the-code"})
    assert response.status_code == 400
    assert google["calls"] == 1


async def test_connecting_again_replaces_the_permission(client, client_file, google, test_db):
    await client.get("/youtube/oauth", params={"state": await _connect(client), "code": "the-code"})
    google["answers"].append(_channel_answer(title="Example Channel TV"))
    google["refresh_token"] = "refresh-2"
    await client.get("/youtube/oauth", params={"state": await _connect(client), "code": "the-code"})

    [channel] = (await client.get("/api/youtube")).json()["channels"]
    assert channel["title"] == "Example Channel TV"
    async with test_db.execute("SELECT credentials FROM youtube_channels") as cursor:
        assert json.loads((await cursor.fetchone())[0])["refresh_token"] == "refresh-2"


@pytest.mark.parametrize("params, text", [
    ({"error": "access_denied"}, "No le diste permiso"),
    ({"state": "unknown", "code": "the-code"}, "caducó"),
])
async def test_google_answers_that_connect_nothing(client, client_file, google, params, text):
    response = await client.get("/youtube/oauth", params=params)
    assert response.status_code == 400
    assert text in response.text
    assert (await client.get("/api/youtube")).json()["channels"] == []


async def test_an_account_without_channel_connects_nothing(client, client_file, google):
    google["answers"] = [{"items": []}]
    response = await client.get("/youtube/oauth", params={"state": await _connect(client), "code": "the-code"})
    assert response.status_code == 400
    assert "no YouTube channel" in response.text
    assert (await client.get("/api/youtube")).json()["channels"] == []


async def test_checking_a_channel(client, client_file, google):
    await client.get("/youtube/oauth", params={"state": await _connect(client), "code": "the-code"})

    google["answers"].append(_channel_answer(hidden=True))
    response = await client.post(f"/api/youtube/channels/{CHANNEL_ID}/check")
    assert response.status_code == 200
    assert response.json()["subscriber_count"] is None

    google["answers"].append(YouTubeAuthError("Google no longer accepts this channel's permission: invalid_grant"))
    response = await client.post(f"/api/youtube/channels/{CHANNEL_ID}/check")
    assert response.status_code == 401
    assert "invalid_grant" in response.json()["detail"]

    google["answers"].append(YouTubeError("YouTube answered 403: quota (quotaExceeded)", "quotaExceeded"))
    assert (await client.post(f"/api/youtube/channels/{CHANNEL_ID}/check")).status_code == 502

    assert (await client.post("/api/youtube/channels/UCother/check")).status_code == 404


async def test_disconnecting_forgets_the_channel(client, client_file, google, test_db):
    await client.get("/youtube/oauth", params={"state": await _connect(client), "code": "the-code"})

    assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 204
    assert (await client.get("/api/youtube")).json()["channels"] == []
    async with test_db.execute("SELECT COUNT(*) FROM youtube_channels") as cursor:
        assert (await cursor.fetchone())[0] == 0
    assert (await client.delete(f"/api/youtube/channels/{CHANNEL_ID}")).status_code == 404


def _http_error(status, reason):
    content = {"error": {"code": status, "message": "The request cannot be completed.", "errors": [{"reason": reason}]}}
    return HttpError(httplib2.Response({"status": status}), json.dumps(content).encode())


def test_google_refusals_keep_their_reason():
    error = youtube_service._http_error(_http_error(403, "quotaExceeded"))
    assert type(error) is YouTubeError
    assert error.reason == "quotaExceeded"
    assert str(error) == "YouTube answered 403: The request cannot be completed. (quotaExceeded)"

    assert isinstance(youtube_service._http_error(_http_error(401, "authError")), YouTubeAuthError)


@pytest.mark.parametrize("content, text", [
    ('{"web": {"client_id": "x"}}', "Desktop app"),
    ("{not json", "Cannot read the OAuth client file"),
])
async def test_a_wrong_client_file_is_explained(client, client_file, content, text):
    client_file.write_text(content, encoding="utf-8")
    response = await client.get("/youtube/connect")
    assert response.status_code == 400
    assert text in response.text
    assert youtube_service._pending == {}


@pytest.mark.parametrize("retryable, error_type", [(False, YouTubeAuthError), (True, YouTubeError)])
async def test_only_a_refused_permission_asks_to_connect_again(monkeypatch, retryable, error_type):
    class Request:
        def execute(self):
            raise RefreshError("invalid_grant" if not retryable else "temporarily_unavailable", retryable=retryable)

    monkeypatch.setattr(youtube_service, "build", lambda *args, **kwargs: object())
    with pytest.raises(YouTubeError) as raised:
        await youtube_service.execute(None, lambda youtube: Request())
    assert type(raised.value) is error_type
