"""
YouTube Service

The owner's YouTube channels: connecting them and calling the YouTube Data API
v3 for them.

Connecting is Google's OAuth for installed apps, with the client file of
config.YOUTUBE_CLIENT_SECRETS_FILE. Google only sends the permission back to
this computer (a loopback address), so the page that starts it must be open at
localhost or 127.0.0.1; the browser comes back to /youtube/oauth on that same
host. Each channel and its credentials go to youtube_channels; the credentials
never leave the server.

The API client is blocking, so every call runs in a thread. What Google
refuses (quota, permissions, a video of someone else...) is raised as
YouTubeError with Google's own reason; a permission Google no longer accepts
(revoked, expired) is YouTubeAuthError: the channel has to be connected again.
"""

import asyncio
import json
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import aiosqlite
import httplib2
import requests
from google.auth.exceptions import RefreshError, TransportError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from oauthlib.oauth2.rfc6749.errors import OAuth2Error

from config import YOUTUBE_CLIENT_SECRETS_FILE

# Full management of the channel's videos: read, update, set thumbnails, upload
SCOPES = ["https://www.googleapis.com/auth/youtube"]
# Page of this app where Google sends the browser back
OAUTH_PATH = "/youtube/oauth"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
# How long Google's consent page may take before its answer is refused
PENDING_SECONDS = 15 * 60
CHANNEL_PARTS = "snippet,contentDetails,statistics,status"
ACTIVE_UPLOAD_SQL = "status IN ('pending', 'uploading', 'stopping', 'processing')"
# What the pages get of a channel (never its credentials)
PUBLIC_COLUMNS = (
    "channel_id", "title", "handle", "thumbnail_url", "long_uploads_status",
    "subscriber_count", "video_count", "connected_at", "refreshed_at", "videos_synced_at",
)


class YouTubeError(Exception):
    """YouTube or Google refused something, or could not be reached; says why."""

    def __init__(self, message: str, reason: str | None = None):
        super().__init__(message)
        self.reason = reason  # Google's reason code (quotaExceeded, forbidden...), if any


class YouTubeAuthError(YouTubeError):
    """Google no longer accepts the channel's permission: it must be connected again."""


class ConnectionExpired(YouTubeError):
    """Google's answer belongs to no connection this server started (or it took too long)."""


class UploadActive(Exception):
    """An upload still holds the channel or local video."""


class ChannelNotFound(LookupError):
    """No connected channel has that id."""


# OAuth flows waiting for Google's answer, by state: (flow, started at)
_pending: dict[str, tuple[Flow, float]] = {}


def is_configured() -> bool:
    """Whether the OAuth client file is there, so channels can be connected."""
    return YOUTUBE_CLIENT_SECRETS_FILE.is_file()


def redirect_uri(base_url: str) -> str | None:
    """Where Google sends the browser back: this server at the host the page
    used, or None when that host is not this computer's loopback address
    (Google only answers installed apps there)."""
    parts = urlsplit(base_url)
    if parts.hostname not in LOOPBACK_HOSTS:
        return None
    return f"{parts.scheme}://{parts.netloc}{OAUTH_PATH}"


def _forget_expired() -> None:
    now = time.monotonic()
    for state in [state for state, (_, started) in _pending.items() if now - started > PENDING_SECONDS]:
        del _pending[state]


def start_connection(redirect: str) -> str:
    """Google's page where the owner picks the channel and lets the app manage it."""
    try:
        client = json.loads(YOUTUBE_CLIENT_SECRETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise YouTubeError(f"Cannot read the OAuth client file {YOUTUBE_CLIENT_SECRETS_FILE}: {error}") from error
    # A "Web application" client would fail at Google with redirect_uri_mismatch
    if not isinstance(client, dict) or "installed" not in client:
        raise YouTubeError(
            f"{YOUTUBE_CLIENT_SECRETS_FILE} is not the OAuth client of a Desktop app (it has no \"installed\" key)"
        )
    flow = Flow.from_client_config(client, scopes=SCOPES, redirect_uri=redirect, autogenerate_code_verifier=True)
    # consent: Google gives a refresh token even if the account allowed this client before
    url, state = flow.authorization_url(access_type="offline", prompt="select_account consent")
    _forget_expired()
    _pending[state] = (flow, time.monotonic())
    return url


async def finish_connection(db: aiosqlite.Connection, state: str, code: str) -> dict:
    """Turn Google's answer into a connected channel and return it."""
    _forget_expired()
    pending = _pending.pop(state, None)
    if pending is None:
        raise ConnectionExpired("This connection was not started by this server or took too long")
    flow = pending[0]
    try:
        await asyncio.to_thread(flow.fetch_token, code=code)
    except (OAuth2Error, Warning) as error:
        # oauthlib warns (raises) when Google grants other scopes than asked
        raise YouTubeError(f"Google refused the permission: {error}") from error
    except requests.RequestException as error:
        raise YouTubeError(f"Could not reach Google: {error}") from error
    credentials = flow.credentials
    if not credentials.refresh_token:
        raise YouTubeError("Google gave no lasting permission (no refresh token)")
    channel = await _read_channel(credentials)
    await db.execute(
        """
        INSERT INTO youtube_channels (
            channel_id, title, handle, thumbnail_url, uploads_playlist_id, long_uploads_status,
            subscriber_count, video_count, credentials
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(channel_id) DO UPDATE SET
            title = excluded.title, handle = excluded.handle, thumbnail_url = excluded.thumbnail_url,
            uploads_playlist_id = excluded.uploads_playlist_id,
            long_uploads_status = excluded.long_uploads_status,
            subscriber_count = excluded.subscriber_count, video_count = excluded.video_count,
            credentials = excluded.credentials, refreshed_at = CURRENT_TIMESTAMP
        """,
        (
            channel["channel_id"], channel["title"], channel["handle"], channel["thumbnail_url"],
            channel["uploads_playlist_id"], channel["long_uploads_status"],
            channel["subscriber_count"], channel["video_count"], credentials.to_json(),
        ),
    )
    await db.commit()
    return await get_channel(db, channel["channel_id"])


async def list_channels(db: aiosqlite.Connection) -> list[dict]:
    """The connected channels, oldest connection first."""
    async with db.execute(
        f"SELECT {', '.join(PUBLIC_COLUMNS)} FROM youtube_channels ORDER BY connected_at, title"
    ) as cursor:
        return [dict(zip(PUBLIC_COLUMNS, row)) for row in await cursor.fetchall()]


async def get_channel(db: aiosqlite.Connection, channel_id: str) -> dict:
    async with db.execute(
        f"SELECT {', '.join(PUBLIC_COLUMNS)} FROM youtube_channels WHERE channel_id = ?", (channel_id,)
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise ChannelNotFound(channel_id)
    return dict(zip(PUBLIC_COLUMNS, row))


async def refresh_channel(db: aiosqlite.Connection, channel_id: str) -> dict:
    """Read the channel again from YouTube, which also proves its permission still works."""
    credentials = await channel_credentials(db, channel_id)
    channel = await _read_channel(credentials)
    if channel["channel_id"] != channel_id:
        raise YouTubeError(f"The permission stored for {channel_id} now reaches {channel['channel_id']}")
    await db.execute(
        """
        UPDATE youtube_channels SET title = ?, handle = ?, thumbnail_url = ?, uploads_playlist_id = ?,
            long_uploads_status = ?, subscriber_count = ?, video_count = ?, refreshed_at = CURRENT_TIMESTAMP
        WHERE channel_id = ?
        """,
        (
            channel["title"], channel["handle"], channel["thumbnail_url"], channel["uploads_playlist_id"],
            channel["long_uploads_status"], channel["subscriber_count"], channel["video_count"], channel_id,
        ),
    )
    await db.commit()
    return await get_channel(db, channel_id)


async def disconnect(db: aiosqlite.Connection, channel_id: str) -> None:
    """Forget the channel, its credentials and its uploads as last read
    (youtube_videos); the links of local videos to them stay.

    The permission is not revoked at Google: other apps using the same OAuth
    client and account share that grant, and revoking it would cut them off
    too. The owner can remove it in their Google account.
    """
    cursor = await db.execute(
        "DELETE FROM youtube_channels WHERE channel_id = ? AND NOT EXISTS ("
        f"SELECT 1 FROM youtube_uploads WHERE channel_id = ? AND {ACTIVE_UPLOAD_SQL})", (channel_id, channel_id),
    )
    await db.commit()
    if cursor.rowcount == 0:
        await get_channel(db, channel_id)  # Raises ChannelNotFound for an unknown channel.
        raise UploadActive(channel_id)


async def channel_credentials(db: aiosqlite.Connection, channel_id: str) -> Credentials:
    async with db.execute("SELECT credentials FROM youtube_channels WHERE channel_id = ?", (channel_id,)) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise ChannelNotFound(channel_id)
    return Credentials.from_authorized_user_info(json.loads(row[0]), SCOPES)


def client(credentials: Credentials):
    """The YouTube Data API client of a channel (blocking: use it inside in_thread)."""
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


async def execute(credentials: Credentials, request: Callable):
    """Run request(youtube) (a googleapiclient request) in a thread and return Google's answer."""
    return await in_thread(lambda: request(client(credentials)).execute())


async def in_thread(work: Callable):
    """Run work() (blocking calls to Google) in a thread; Google's refusals become YouTubeError."""
    try:
        return await asyncio.to_thread(work)
    except RefreshError as error:
        # Google's token server failing for a moment is no reason to connect again
        if error.retryable:
            raise YouTubeError(f"Google could not renew this channel's permission now: {error}") from error
        raise YouTubeAuthError(f"Google no longer accepts this channel's permission: {error}") from error
    except HttpError as error:
        raise _http_error(error) from error
    except (TransportError, httplib2.HttpLib2Error, OSError) as error:
        raise YouTubeError(f"Could not reach YouTube: {error}") from error


def _http_error(error: HttpError) -> YouTubeError:
    """Google's refusal with its own message and reason."""
    details = error.error_details if isinstance(error.error_details, list) else []
    reasons = [detail["reason"] for detail in details if isinstance(detail, dict) and detail.get("reason")]
    reason = reasons[0] if reasons else None
    message = f"YouTube answered {error.status_code}: {error.reason}" + (f" ({', '.join(reasons)})" if reasons else "")
    if error.status_code == 401:
        return YouTubeAuthError(message, reason)
    return YouTubeError(message, reason)


async def _read_channel(credentials: Credentials) -> dict:
    """The channel the credentials manage, as stored in youtube_channels."""
    answer = await execute(credentials, lambda youtube: youtube.channels().list(part=CHANNEL_PARTS, mine=True))
    items = answer.get("items") or []
    if not items:
        raise YouTubeError("The Google account chosen has no YouTube channel")
    if len(items) > 1:
        raise YouTubeError(f"Google answered {len(items)} channels for one permission")
    item = items[0]
    snippet, statistics = item["snippet"], item["statistics"]
    thumbnails = snippet.get("thumbnails", {})
    thumbnail = thumbnails.get("medium") or thumbnails.get("default")
    return {
        "channel_id": item["id"],
        "title": snippet["title"],
        "handle": snippet.get("customUrl"),
        "thumbnail_url": thumbnail["url"] if thumbnail else None,
        "uploads_playlist_id": item["contentDetails"]["relatedPlaylists"]["uploads"],
        "long_uploads_status": item.get("status", {}).get("longUploadsStatus"),
        "subscriber_count": None if statistics.get("hiddenSubscriberCount") else int(statistics["subscriberCount"]),
        "video_count": int(statistics["videoCount"]),
    }
