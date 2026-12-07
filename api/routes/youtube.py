"""
YouTube API Routes

The owner's connected YouTube channels, for Settings > YouTube and the header,
which local video is which of their videos (the library), what the video
page's YouTube tab sends to one and the uploads of new ones. Connecting happens on pages (/youtube/connect
and /youtube/oauth in api/main.py), because Google sends the browser back to
this server.
"""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import AwareDatetime, BaseModel, Field

from database.db import get_db
from i18n.i18n import translate as t
from job_queue.queue import enqueue_upload
from services import youtube_publish, youtube_service, youtube_upload, youtube_videos
from services.youtube_service import (
    ChannelNotFound,
    UploadActive,
    YouTubeAuthError,
    YouTubeError,
    disconnect,
    is_configured,
    list_channels,
    refresh_channel,
)

router = APIRouter()


class YouTubeLink(BaseModel):
    """The channel video a local video is; title and the rest are None while its channel is not connected.

    sent: the app has sent it something. pending: the video has thumbnails
    made after it was uploaded and after the app's last send to it.
    """
    youtube_video_id: str
    linked_by: Literal['file_name', 'owner', 'upload']
    title: str | None = None
    privacy_status: str | None = None
    publish_at: str | None = None
    sent: bool
    pending: bool


class YouTubeSuggestion(BaseModel):
    """A channel video whose title is the local video's name."""
    youtube_video_id: str
    title: str


class VideoYouTube(BaseModel):
    """What the library shows of YouTube for one video (see youtube_videos.library_state)."""
    link: YouTubeLink | None = None
    suggestion: YouTubeSuggestion | None = None


class LinkRequest(BaseModel):
    youtube_video_id: str


class SendRequest(BaseModel):
    """What to change in the linked channel video; what is left out stays as it is."""
    youtube_video_id: str = Field(min_length=1)
    title: str | None = None
    description: str | None = None
    thumbnail_id: int | None = None
    schedule: Literal[youtube_publish.SCHEDULES] | None = None
    publish_at: AwareDatetime | None = None


class UploadRequest(BaseModel):
    """What a new upload of a local video is like on the channel."""
    channel_id: str
    title: str
    description: str
    thumbnail_id: int | None
    privacy: Literal[youtube_upload.PRIVACIES]
    publish_at: AwareDatetime | None  # only for a private video: when it becomes public
    playlist_id: str | None
    made_for_kids: bool
    category_id: str = Field(min_length=1)
    language: str | None
    tags: list[str]
    checked_upload_ids: list[int] = Field(default_factory=list)


def youtube_http_error(error: YouTubeError) -> HTTPException:
    """401: the channel must be connected again; 502: anything else Google refused."""
    return HTTPException(status_code=401 if isinstance(error, YouTubeAuthError) else 502, detail=str(error))


@router.get("")
async def youtube_status():
    """Whether channels can be connected, and the connected ones."""
    async with get_db() as db:
        channels = await list_channels(db)
    return {
        "configured": is_configured(),
        "client_file": str(youtube_service.YOUTUBE_CLIENT_SECRETS_FILE),
        "channels": channels,
    }


@router.post("/channels/{channel_id}/check")
async def check_channel(channel_id: str):
    """Read the channel again from YouTube: fresh figures, and proof its permission still works."""
    try:
        async with get_db() as db:
            return await refresh_channel(db, channel_id)
    except ChannelNotFound as error:
        raise HTTPException(status_code=404, detail=f"Channel not connected: {channel_id}") from error
    except YouTubeError as error:
        raise youtube_http_error(error) from error


@router.delete("/channels/{channel_id}", status_code=204)
async def disconnect_channel(channel_id: str):
    """Forget a channel and its credentials (Google keeps the grant; see disconnect)."""
    try:
        async with get_db() as db:
            await disconnect(db, channel_id)
    except UploadActive as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_upload.channel_busy')) from error
    except ChannelNotFound as error:
        raise HTTPException(status_code=404, detail=f"Channel not connected: {channel_id}") from error
    return Response(status_code=204)


@router.get("/channels/{channel_id}/upload-options")
async def upload_options(
    channel_id: str,
    region: str = Query(pattern="^[A-Z]{2}$"),
    language: str = Query(min_length=2),
):
    """What a channel's upload form offers: playlists, categories (of the region), languages and its defaults."""
    try:
        async with get_db() as db:
            return await youtube_upload.options(db, channel_id, region, language)
    except ChannelNotFound as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_channel_gone')) from error
    except YouTubeError as error:
        raise youtube_http_error(error) from error


@router.put("/channels/{channel_id}/upload-defaults", status_code=204)
async def save_upload_defaults(channel_id: str, defaults: youtube_upload.UploadDefaults):
    """What the channel's new uploads start with (Settings > YouTube)."""
    try:
        async with get_db() as db:
            await youtube_upload.save_defaults(db, channel_id, defaults)
    except ChannelNotFound as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_channel_gone')) from error
    return Response(status_code=204)


@router.post("/sync")
async def sync_videos(force: bool = False, channel: str | None = None):
    """Read the channels' uploads again if the last read is old (always with force;
    only one channel's with channel), and link local videos by file name."""
    try:
        async with get_db() as db:
            if channel:
                try:
                    await youtube_service.get_channel(db, channel)
                except ChannelNotFound as error:
                    raise HTTPException(status_code=404, detail=f"Channel not connected: {channel}") from error
            return await youtube_videos.sync(db, force, channel)
    except YouTubeError as error:
        raise youtube_http_error(error) from error


@router.put("/links/{video_id}", status_code=204)
async def link_video(video_id: int, request: LinkRequest):
    """The owner links a local video to one of the channel videos."""
    try:
        async with get_db() as db:
            await youtube_videos.link(db, video_id, request.youtube_video_id)
    except UploadActive as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_upload.video_busy')) from error
    except youtube_videos.NotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except youtube_videos.LinkConflict as error:
        raise HTTPException(
            status_code=409, detail=t('api.errors.youtube_link_conflict', video=youtube_videos.file_title(error.filename))
        ) from error
    return Response(status_code=204)


@router.delete("/links/{video_id}", status_code=204)
async def unlink_video(video_id: int):
    """The owner unlinks a local video: it is not linked automatically again."""
    try:
        async with get_db() as db:
            await youtube_videos.unlink(db, video_id)
    except UploadActive as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_upload.video_busy')) from error
    except youtube_videos.NotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return Response(status_code=204)


@router.get("/channel-videos")
async def channel_videos(
    channel: str | None = Query(default=None, description="One channel's videos; every channel's without it"),
    filter_name: str = Query(default="all", alias="filter", pattern=f"^({'|'.join(youtube_videos.CHANNEL_FILTERS)})$"),
    sort: str = Query(default="upcoming", pattern=f"^({'|'.join(youtube_videos.CHANNEL_SORTS)})$"),
    search: str | None = Query(default=None, max_length=200),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=48, ge=1, le=500),
):
    """The connected channels' videos as last read, for the library's channel view
    and for choosing which one a local video is (see youtube_videos.channel_videos).
    With a channel, the answer also has the channel."""
    search = search.strip() if search else None
    async with get_db() as db:
        try:
            found = await youtube_service.get_channel(db, channel) if channel else None
        except ChannelNotFound as error:
            raise HTTPException(status_code=404, detail=f"Channel not connected: {channel}") from error
        listing = await youtube_videos.channel_videos(db, channel, filter_name, sort, search, skip, limit)
    return {"channel": found, **listing}


@router.get("/videos/{video_id}")
async def video_youtube(video_id: int):
    """What the app knows of a local video on YouTube: its link or suggestion, what it has sent
    to it and its newest upload."""
    try:
        async with get_db() as db:
            state = await youtube_videos.video_state(db, video_id)
            return {
                **VideoYouTube(**state).model_dump(),
                "sends": await youtube_publish.sends(db, video_id),
                "upload": await youtube_upload.latest(db, video_id),
                "unverified_uploads": await youtube_upload.unverified(db, video_id),
            }
    except youtube_videos.NotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/videos/{video_id}/current")
async def video_on_youtube(video_id: int):
    """The linked channel video as YouTube has it now."""
    try:
        async with get_db() as db:
            return await youtube_publish.linked_video(db, video_id)
    except youtube_publish.NotLinked as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ChannelNotFound as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_channel_gone')) from error
    except YouTubeError as error:
        raise youtube_http_error(error) from error


@router.post("/videos/{video_id}/send")
async def send_to_youtube(video_id: int, request: SendRequest):
    """Change in the linked channel video what the owner confirmed; returns the send as logged."""
    try:
        async with get_db() as db:
            return await youtube_publish.send(db, video_id, **request.model_dump())
    except UploadActive as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_upload.video_busy')) from error
    except youtube_publish.LinkChanged as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except youtube_publish.SendRefused as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except youtube_publish.NotLinked as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ChannelNotFound as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_channel_gone')) from error
    except YouTubeError as error:
        raise youtube_http_error(error) from error


@router.post("/videos/{video_id}/upload")
async def upload_to_youtube(video_id: int, request: UploadRequest):
    """Queue the upload of a local video to a channel; the worker runs it (a task of the queue)."""
    try:
        async with get_db() as db:
            upload = await youtube_upload.start(db, video_id, **request.model_dump())
            if not await enqueue_upload(upload["id"]):
                await youtube_upload.discard(db, upload["id"])
                raise HTTPException(status_code=503, detail=t('api.errors.failed_enqueue_upload'))
            return upload
    except (youtube_upload.UploadRefused, youtube_publish.SendRefused) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except youtube_upload.UploadNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ChannelNotFound as error:
        raise HTTPException(status_code=409, detail=t('api.errors.youtube_channel_gone')) from error
