"""
Test Configuration and Fixtures

Shared fixtures for all tests in the project.
"""

import sys

import pytest
import aiosqlite
from pathlib import Path
from typing import AsyncGenerator
from httpx import AsyncClient, ASGITransport

# Project paths
ROOT_DIR = Path(__file__).parent.parent
SCHEMA_PATH = ROOT_DIR / "database" / "schema.sql"


@pytest.fixture(autouse=True)
def isolated_runtime_paths(monkeypatch, tmp_path):
    """Point every test at temporary output and database locations.

    Tests must never read or write the owner's output folder or database,
    including through modules that copied these settings at import time.
    """
    import config

    paths = {
        "OUTPUT_DIR": tmp_path / "isolated_output",
        "DATABASE_PATH": tmp_path / "isolated_database" / "thumbnails.db",
        # The owner's YouTube OAuth client: tests that connect bring their own
        "YOUTUBE_CLIENT_SECRETS_FILE": tmp_path / "isolated_youtube_oauth_client.json",
    }
    project_dir = str(ROOT_DIR)
    for module in list(sys.modules.values()):
        if module is not config and not (getattr(module, "__file__", None) or "").startswith(project_dir):
            continue
        for name, value in paths.items():
            if name in vars(module):
                monkeypatch.setattr(module, name, value)


# =============================================================================
# DATABASE FIXTURES
# =============================================================================

@pytest.fixture
async def test_db() -> AsyncGenerator[aiosqlite.Connection, None]:
    """
    Create an in-memory SQLite database with the full schema.

    Yields:
        aiosqlite.Connection: Database connection ready for use
    """
    from database.db import _run_migrations

    async with aiosqlite.connect(":memory:") as db:
        await db.execute("PRAGMA foreign_keys = ON")
        await db.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        # Match application startup, including tables introduced by migrations.
        await _run_migrations(db)
        yield db


@pytest.fixture
async def sample_video(test_db: aiosqlite.Connection) -> dict:
    """
    Create a sample video in the test database.

    Returns:
        dict: Video record with id, filename, filepath, status
    """
    cursor = await test_db.execute(
        """
        INSERT INTO videos (filename, filepath, status)
        VALUES (?, ?, ?)
        """,
        ("test_video.mp4", "/tmp/test_video.mp4", "pending")
    )
    await test_db.commit()
    video_id = cursor.lastrowid

    return {
        "id": video_id,
        "filename": "test_video.mp4",
        "filepath": "/tmp/test_video.mp4",
        "status": "pending"
    }


@pytest.fixture
async def analyzing_video(test_db: aiosqlite.Connection) -> dict:
    """
    Create a video in 'analyzing' state.

    Returns:
        dict: Video record in analyzing state
    """
    cursor = await test_db.execute(
        """
        INSERT INTO videos (filename, filepath, status)
        VALUES (?, ?, ?)
        """,
        ("analyzing_video.mp4", "/tmp/analyzing_video.mp4", "analyzing_faces")
    )
    await test_db.commit()
    video_id = cursor.lastrowid

    return {
        "id": video_id,
        "filename": "analyzing_video.mp4",
        "filepath": "/tmp/analyzing_video.mp4",
        "status": "analyzing_faces"
    }


@pytest.fixture
async def analyzed_video(test_db: aiosqlite.Connection) -> dict:
    """
    Create a video that has been analyzed (ready for generation).

    Returns:
        dict: Video record with analyzed status
    """
    cursor = await test_db.execute(
        """
        INSERT INTO videos (filename, filepath, status)
        VALUES (?, ?, ?)
        """,
        ("analyzed_video.mp4", "/tmp/analyzed_video.mp4", "analyzed")
    )
    await test_db.commit()
    video_id = cursor.lastrowid

    return {
        "id": video_id,
        "filename": "analyzed_video.mp4",
        "filepath": "/tmp/analyzed_video.mp4",
        "status": "analyzed"
    }


@pytest.fixture
async def sample_cluster(test_db: aiosqlite.Connection, analyzed_video: dict) -> dict:
    """
    Create a sample cluster for a video.

    Returns:
        dict: Cluster record
    """
    cursor = await test_db.execute(
        """
        INSERT INTO clusters (video_id, cluster_index, num_frames, representative_frame, cluster_type, view_mode)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (analyzed_video["id"], 0, 10, "analyzed_video/frames/frame_001.jpg", "person", "person")
    )
    await test_db.commit()
    cluster_id = cursor.lastrowid

    return {
        "id": cluster_id,
        "video_id": analyzed_video["id"],
        "cluster_index": 0,
        "num_frames": 10,
        "representative_frame": "analyzed_video/frames/frame_001.jpg"
    }


@pytest.fixture
async def sample_generation_job(test_db: aiosqlite.Connection, analyzed_video: dict, sample_cluster: dict) -> dict:
    """
    Create a sample generation job in 'pending' state.

    Returns:
        dict: Generation job record
    """
    job_id = await insert_job(
        test_db, analyzed_video["id"], sample_cluster["id"], "pending", progress=0
    )

    return {
        "id": job_id,
        "video_id": analyzed_video["id"],
        "cluster_ids": [sample_cluster["id"]],
        "num_images": 5,
        "status": "pending",
        "progress": 0
    }


@pytest.fixture
async def generating_job(test_db: aiosqlite.Connection, analyzed_video: dict, sample_cluster: dict) -> dict:
    """
    Create a generation job in 'generating' state.

    Returns:
        dict: Generation job record with generating status
    """
    job_id = await insert_job(
        test_db, analyzed_video["id"], sample_cluster["id"], "generating", progress=40
    )

    return {
        "id": job_id,
        "video_id": analyzed_video["id"],
        "cluster_ids": [sample_cluster["id"]],
        "num_images": 5,
        "status": "generating",
        "progress": 40
    }


# =============================================================================
# APP AND CLIENT FIXTURES
# =============================================================================

@pytest.fixture
async def app(test_db: aiosqlite.Connection):
    """
    Create FastAPI app with test database.

    This fixture patches the database module to use the test database.
    """
    from unittest.mock import patch, AsyncMock
    from contextlib import asynccontextmanager, ExitStack
    from api.main import app as fastapi_app
    from api.routes import videos, analysis, generation, thumbnails, events, directories, titles, tasks, people, settings, youtube

    # Create a mock for get_db that returns our test_db
    @asynccontextmanager
    async def mock_get_db():
        yield test_db

    # Patch route imports explicitly; imports may be cached between test cases.
    with ExitStack() as stack:
        stack.enter_context(patch('database.db.get_db', mock_get_db))
        for module in (videos, analysis, generation, thumbnails, events, directories, titles, tasks, people, settings, youtube):
            stack.enter_context(patch.object(module, 'get_db', mock_get_db))
        stack.enter_context(patch('api.main.get_db', mock_get_db))
        stack.enter_context(patch('api.main.init_db', new_callable=AsyncMock))
        stack.enter_context(patch('api.main.close_db', new_callable=AsyncMock))
        mock_health = stack.enter_context(
            patch('job_queue.client.RedisManager.health_check', new_callable=AsyncMock)
        )
        mock_health.return_value = False
        yield fastapi_app


@pytest.fixture
async def client(app) -> AsyncGenerator[AsyncClient, None]:
    """
    Create async HTTP client for testing API endpoints.

    Yields:
        AsyncClient: httpx client configured for the test app
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as ac:
        yield ac


# =============================================================================
# TASK SERVICE FIXTURES
# =============================================================================

@pytest.fixture
async def task_service(test_db: aiosqlite.Connection):
    """
    Create TaskService instance with test database.

    Returns:
        TaskService: Service instance ready for testing
    """
    from unittest.mock import patch
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_get_db():
        yield test_db

    with patch('database.db.get_db', mock_get_db):
        from services.task_service import TaskService
        service = TaskService(test_db)
        yield service


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

async def insert_video(db: aiosqlite.Connection, filename: str, status: str) -> int:
    """
    Helper to insert a video with given status.

    Args:
        db: Database connection
        filename: Video filename
        status: Video status

    Returns:
        int: Video ID
    """
    cursor = await db.execute(
        """
        INSERT INTO videos (filename, filepath, status)
        VALUES (?, ?, ?)
        """,
        (filename, f"/tmp/{filename}", status)
    )
    await db.commit()
    return cursor.lastrowid


async def insert_job(
    db: aiosqlite.Connection,
    video_id: int,
    cluster_id: int,
    status: str,
    progress: int = 0
) -> int:
    """
    Helper to insert a generation job linked to one cluster as person_01.

    Args:
        db: Database connection
        video_id: Video ID
        cluster_id: Cluster ID
        status: Job status
        progress: Job progress (0-100)

    Returns:
        int: Job ID
    """
    cursor = await db.execute(
        """
        INSERT INTO generation_jobs (video_id, num_images, status, progress)
        VALUES (?, ?, ?, ?)
        """,
        (video_id, 5, status, progress)
    )
    job_id = cursor.lastrowid
    await db.execute(
        """
        INSERT INTO generation_job_clusters (job_id, cluster_id, person_id, cluster_order)
        VALUES (?, ?, 'person_01', 0)
        """,
        (job_id, cluster_id)
    )
    await db.commit()
    return job_id


async def insert_cluster(db: aiosqlite.Connection, video_id: int, cluster_index: int = 0) -> int:
    """
    Helper to insert a cluster for a video.

    Args:
        db: Database connection
        video_id: Video ID
        cluster_index: Cluster index

    Returns:
        int: Cluster ID
    """
    cursor = await db.execute(
        """
        INSERT INTO clusters (video_id, cluster_index, num_frames, representative_frame, cluster_type, view_mode)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (video_id, cluster_index, 10, f"video_{video_id}/frames/frame_{cluster_index}.jpg", "person", "person")
    )
    await db.commit()
    return cursor.lastrowid


async def provision_uploaded_face(db, cluster_id):
    """A real synthetic original for tests whose subject is queue/job behavior."""
    import base64
    import io
    from PIL import Image
    from services.reference_service import ReferenceService, VisualReference

    async with db.execute("SELECT video_id FROM clusters WHERE id=?", [cluster_id]) as cursor:
        video_id = (await cursor.fetchone())[0]
    data = io.BytesIO()
    Image.new("RGB", (64, 64), (60, 100, 150)).save(data, "PNG")
    service = ReferenceService(db)
    asset = await service.upload(video_id, "synthetic-face.png", base64.b64encode(data.getvalue()).decode())
    await service.insert(video_id, [VisualReference(
        role="face", person_id=cluster_id, source_type="upload", source=asset["source"],
        primary=True, crop=(0, 0, 64, 64), identity_confirmed=True,
    ).model_dump()])
    await db.commit()


# Every blendshape the MediaPipe face landmarker reports
BLENDSHAPES = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
    "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
)


def portrait(score=80.0, lip_gap=0.02, look=None, **changes):
    """Portrait measurements of a clear, frontal, closed-mouth face in colour (faces.json form).

    Blendshapes are given by name (e.g. jawOpen=0.4) among the other changes.
    """
    from services.portrait_quality import VERSION

    shapes = {name: 0.0 for name in BLENDSHAPES}
    shapes.update({name: changes.pop(name) for name in list(changes) if name in shapes})
    result = {
        "eye_openness": 0.3, "sharpness": 120.0, "brightness": 120.0, "occlusion": 0.0,
        "mouth_openness": 0.05, "mouth_asymmetry": 0.0, "score": score, "issues": [],
        "reference_version": VERSION, "temporal_change": 0.05,
        "expression_details": {"lip_gap": lip_gap, "blendshapes": shapes, "motion": [lip_gap, 0, 0, 0, 0, 0]},
        "look": look or {"hair": [120.0, 140.0, 150.0], "skin": [190.0, 140.0, 150.0],
                         "clothes": [80.0, 128.0, 128.0], "hair_share": 0.2},
    }
    result.update(changes)
    return result
