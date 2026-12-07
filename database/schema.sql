-- YouTube Thumbnail Generator - Database Schema
-- =============================================
-- SQLite database for managing videos, clusters, and generation jobs

-- Enable foreign keys
PRAGMA foreign_keys = ON;

-- =============================================================================
-- DIRECTORIES TABLE
-- =============================================================================
-- Saved video directories for multi-directory support

CREATE TABLE IF NOT EXISTS directories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    name TEXT,                        -- Optional user-friendly alias
    alternative_paths TEXT NOT NULL DEFAULT '[]',  -- JSON list: the same folder from other machines, by preference
    last_scanned_at TIMESTAMP,        -- When directory was last scanned
    video_count INTEGER DEFAULT 0,    -- Cached count of videos
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- =============================================================================
-- VIDEOS TABLE
-- =============================================================================
-- Registered videos from the videos directory

CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    directory_id INTEGER,             -- Source directory (nullable for backwards compat)
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL UNIQUE,
    duration_seconds REAL,
    status TEXT DEFAULT 'pending',
    -- Status values:
    --   pending     - Not yet analyzed
    --   analyzing   - Analysis in progress
    --   analyzed    - Analysis complete, ready for generation
    --   generating  - Thumbnail generation in progress
    --   completed   - Thumbnails generated
    --   error       - An error occurred
    error_message TEXT,
    is_hidden BOOLEAN DEFAULT FALSE,  -- Hidden videos don't appear in normal lists
    -- Background of its thumbnails (Generate step 2): 'photos' (its setting photos)
    -- or 'ai' (the AI chooses); NULL until the user picks one
    environment_source TEXT CHECK(environment_source IN ('photos', 'ai')),
    -- The analysis that owns the video, queued or running (NULL: none), and the
    -- status the video returns to if that analysis never starts
    analysis_run TEXT,
    analysis_previous_status TEXT,
    -- How its last analysis ended: 'completed', 'cancelled' or 'error' (the reason
    -- is error_message). NULL while one is queued or running, or if none ended yet
    analysis_outcome TEXT,
    -- Face file fingerprint and parameters of the grouping committed to this database.
    clustering_inputs TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (directory_id) REFERENCES directories(id) ON DELETE SET NULL
);

-- =============================================================================
-- CLUSTERS TABLE
-- =============================================================================
-- Face clusters detected in each video
-- Each cluster represents a person or "character" appearance
--
-- Cluster types:
--   'person'       - Groups faces by facial similarity (DBSCAN result)
--   'person_scene' - Subdivides a person cluster by video scene
--
-- The person_scene clusters have a parent_cluster_id pointing to their person cluster.
-- This allows two views: unified by person, or split by person+scene.

CREATE TABLE IF NOT EXISTS clusters (
    reference_format TEXT NOT NULL DEFAULT 'photos',
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    cluster_index INTEGER NOT NULL,  -- 0, 1, 2... (ordered by size)
    label TEXT,                       -- Optional user-assigned name
    description TEXT,                 -- Optional notes/comments about this cluster
    num_frames INTEGER NOT NULL,      -- Number of frames in this cluster
    representative_frame TEXT NOT NULL,  -- Path to best representative frame
    embedding_centroid BLOB,          -- Centroid embedding (512 floats, serialized)
    cluster_type TEXT DEFAULT 'person',  -- 'person' or 'person_scene'
    parent_cluster_id INTEGER DEFAULT NULL,  -- FK to parent cluster (for person_scene)
    scene_index INTEGER DEFAULT NULL,  -- Scene number (only for person_scene clusters)
    view_mode TEXT,                   -- 'person' or 'person_scene' (V2 architecture)
    representative_frame_id INTEGER REFERENCES video_frames(id) ON DELETE SET NULL,
    physical_description TEXT,        -- Cached LLM-generated facial description (face/hair/skin/build)
    physical_description_updated_at TIMESTAMP,  -- When physical_description was last generated
    is_picture INTEGER NOT NULL DEFAULT 0,  -- A face that never moves: a painting, poster or photo
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE,
    FOREIGN KEY (parent_cluster_id) REFERENCES clusters(id) ON DELETE CASCADE,
    UNIQUE(video_id, cluster_index, view_mode)
);

-- =============================================================================
-- CLUSTER FRAMES TABLE
-- =============================================================================
-- Individual frames belonging to each cluster
-- Allows viewing more examples of each detected person

CREATE TABLE IF NOT EXISTS cluster_frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id INTEGER NOT NULL,
    frame_path TEXT NOT NULL,
    quality_score REAL,
    expression TEXT,  -- mouth_closed, smiling, neutral, mouth_open
    similarity_score REAL,  -- Similarity to cluster centroid
    is_reference INTEGER DEFAULT 0,  -- 1 if this frame is selected as AI reference
    reference_order INTEGER DEFAULT NULL,  -- Order in reference list (1-10), NULL if not reference
    scene_index INTEGER DEFAULT NULL,  -- Scene number from video (0, 1, 2...) for grouping by scene
    FOREIGN KEY (cluster_id) REFERENCES clusters(id) ON DELETE CASCADE
);

-- =============================================================================
-- GENERATION JOBS TABLE
-- =============================================================================
-- Thumbnail generation jobs

CREATE TABLE IF NOT EXISTS generation_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    num_images INTEGER DEFAULT 5,    -- Number of images to generate
    preferred_expression TEXT,       -- smiling, mouth_closed, neutral
    status TEXT DEFAULT 'pending',
    -- Status values:
    --   pending      - Job created, waiting to start
    --   transcribing - Transcribing audio
    --   prompting    - Generating prompts with LLM
    --   generating   - Generating thumbnail images
    --   completed    - All thumbnails generated
    --   cancelled    - Job was cancelled
    --   error        - An error occurred
    progress INTEGER DEFAULT 0,      -- 0-100 percentage
    error_message TEXT,
    -- The process executing this job (worker or CLI). Creation time prevents PID reuse.
    executor_host TEXT,
    executor_pid INTEGER,
    executor_started_at REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
);

-- =============================================================================
-- GENERATION JOB CLUSTERS TABLE (multi-cluster references per job)
-- =============================================================================
-- Each row maps one cluster to a person_id (person_01, person_02, ...) within
-- a generation job, so the LLM and image generator can label reference frames
-- deterministically.
CREATE TABLE IF NOT EXISTS generation_job_clusters (
    job_id INTEGER NOT NULL,
    cluster_id INTEGER NOT NULL,
    person_id TEXT NOT NULL,           -- 'person_01', 'person_02', ...
    cluster_order INTEGER NOT NULL,    -- 0, 1, 2... (UI order)
    PRIMARY KEY (job_id, cluster_id),
    FOREIGN KEY (job_id) REFERENCES generation_jobs(id) ON DELETE CASCADE,
    FOREIGN KEY (cluster_id) REFERENCES clusters(id) ON DELETE CASCADE
);

-- =============================================================================
-- THUMBNAILS TABLE
-- =============================================================================
-- Generated thumbnail images

CREATE TABLE IF NOT EXISTS thumbnails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    image_index INTEGER NOT NULL,     -- 1, 2, 3... (sequential image number)
    filepath TEXT NOT NULL,           -- Path to the FINAL image shown to the user (swap-applied if any)
    prompt_text TEXT,                 -- The image prompt used
    suggested_title TEXT,             -- Suggested video title
    text_overlay TEXT,                -- Suggested text overlay
    raw_path TEXT,                    -- Path to the pre-face-swap image (NULL if swap never applied)
    face_swap_applied INTEGER DEFAULT 0,  -- 1 if a face swap was applied to produce filepath
    face_swap_metadata TEXT,          -- JSON: FaceSwapResult.to_metadata() — per-face decisions
    face_match_status TEXT,           -- NULL (not scored) | matched | missing | no_reference (services/face_match.py)
    face_match_score REAL,            -- Lowest similarity of the job's people to their faces (when matched)
    face_match_people TEXT,           -- JSON: [{person_id, cluster_id, similarity}], similarity NULL when not found
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (job_id) REFERENCES generation_jobs(id) ON DELETE CASCADE
);

-- =============================================================================
-- GENERATED TITLES TABLE
-- =============================================================================
-- AI-generated titles for videos (persisted across sessions)

CREATE TABLE IF NOT EXISTS generated_titles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    title_text TEXT NOT NULL,
    style TEXT,                       -- neutral, seo, clickbait, custom
    language TEXT DEFAULT 'es',       -- es, en, fr, it, de, pt
    provider TEXT,                    -- anthropic, openai, google, xai
    model TEXT,                       -- Model used for generation
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
);

-- =============================================================================
-- GENERATED DESCRIPTIONS TABLE
-- =============================================================================
-- AI-generated descriptions for videos (persisted across sessions)

CREATE TABLE IF NOT EXISTS generated_descriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    description_text TEXT NOT NULL,
    style TEXT,                       -- informative, seo, minimal, custom
    language TEXT DEFAULT 'es',       -- es, en, fr, it, de, pt
    length TEXT DEFAULT 'medium',     -- short, medium, long, very_long
    provider TEXT,                    -- anthropic, openai, google, xai
    model TEXT,                       -- Model used for generation
    include_timestamps BOOLEAN DEFAULT 0,
    include_hashtags BOOLEAN DEFAULT 0,
    include_emojis BOOLEAN DEFAULT 0,
    include_social_links BOOLEAN DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
);

-- =============================================================================
-- APP SETTINGS TABLE
-- =============================================================================
-- One row: the AI engines and the values every video's Generate form starts
-- with, as JSON (services/settings_service.py). No row: config.py defaults.

CREATE TABLE IF NOT EXISTS app_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- =============================================================================
-- YOUTUBE CHANNELS TABLE
-- =============================================================================
-- The owner's connected YouTube channels (services/youtube_service.py): what
-- YouTube says of each one when it was connected or last read, and the OAuth
-- credentials (refresh token) the app acts with. Private: never leaves the app.

CREATE TABLE IF NOT EXISTS youtube_channels (
    channel_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    handle TEXT,                      -- "@name", NULL if the channel has none
    thumbnail_url TEXT,
    uploads_playlist_id TEXT NOT NULL,
    long_uploads_status TEXT,         -- allowed, eligible, disallowed...
    subscriber_count INTEGER,         -- NULL when the channel hides it
    video_count INTEGER,
    credentials TEXT NOT NULL,        -- google.oauth2 authorized user JSON
    connected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    refreshed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    videos_synced_at TIMESTAMP,       -- last read of its uploads into youtube_videos
    upload_defaults TEXT              -- JSON: what a new upload starts with (services/youtube_upload.py)
);

-- Each connected channel's uploads as last read from YouTube (services/youtube_videos.py).
-- Refreshed per channel and removed when the channel is disconnected.
CREATE TABLE IF NOT EXISTS youtube_videos (
    youtube_video_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL REFERENCES youtube_channels(channel_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    privacy_status TEXT NOT NULL,     -- public, unlisted, private
    publish_at TEXT,                  -- scheduled publication of a private video (UTC, ISO 8601)
    published_at TEXT,
    file_name TEXT,                   -- name of the file that was uploaded (fileDetails.fileName)
    duration_seconds REAL,
    thumbnail_url TEXT
);

-- Which channel video each local video is. A row without youtube_video_id is a
-- video the owner unlinked: it is never linked automatically again. Links stay
-- when a channel is disconnected; one whose video left the channel is dropped.
CREATE TABLE IF NOT EXISTS youtube_links (
    video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
    channel_id TEXT,
    youtube_video_id TEXT UNIQUE,
    linked_by TEXT NOT NULL CHECK (linked_by IN ('file_name', 'owner', 'upload')),
    linked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    uploaded_at TEXT                  -- upload time first known for this link, before a public release
);

-- What the app sent to each linked channel video (services/youtube_publish.py):
-- changes is JSON with what each field was before and became.
CREATE TABLE IF NOT EXISTS youtube_sends (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    youtube_video_id TEXT NOT NULL,
    changes TEXT NOT NULL,
    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Uploads of local videos to a channel (services/youtube_upload.py), run by the
-- worker. request is JSON with what the owner chose (title, description,
-- thumbnail, visibility...); youtube_video_id is set once YouTube has the video.
CREATE TABLE IF NOT EXISTS youtube_uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    channel_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'uploading', 'stopping', 'processing', 'completed', 'cancelled', 'error')),
    request TEXT NOT NULL,
    bytes_sent INTEGER NOT NULL DEFAULT 0,
    bytes_total INTEGER,
    final_chunk_pending INTEGER NOT NULL DEFAULT 0,
    youtube_video_id TEXT,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- =============================================================================
-- INDICES FOR PERFORMANCE
-- =============================================================================

CREATE INDEX IF NOT EXISTS idx_directories_path ON directories(path);
CREATE INDEX IF NOT EXISTS idx_videos_directory ON videos(directory_id);
CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
CREATE INDEX IF NOT EXISTS idx_videos_filepath ON videos(filepath);
CREATE INDEX IF NOT EXISTS idx_youtube_videos_channel ON youtube_videos(channel_id);
CREATE INDEX IF NOT EXISTS idx_youtube_sends_video ON youtube_sends(video_id);
CREATE INDEX IF NOT EXISTS idx_youtube_uploads_video ON youtube_uploads(video_id);
CREATE INDEX IF NOT EXISTS idx_videos_hidden ON videos(is_hidden);
CREATE INDEX IF NOT EXISTS idx_clusters_video ON clusters(video_id);
CREATE INDEX IF NOT EXISTS idx_clusters_type ON clusters(video_id, cluster_type);
CREATE INDEX IF NOT EXISTS idx_clusters_parent ON clusters(parent_cluster_id);
CREATE INDEX IF NOT EXISTS idx_cluster_frames_cluster ON cluster_frames(cluster_id);
CREATE INDEX IF NOT EXISTS idx_cluster_frames_reference ON cluster_frames(cluster_id, is_reference);
CREATE INDEX IF NOT EXISTS idx_cluster_frames_scene ON cluster_frames(cluster_id, scene_index);
CREATE INDEX IF NOT EXISTS idx_jobs_video ON generation_jobs(video_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON generation_jobs(status);
CREATE INDEX IF NOT EXISTS idx_job_clusters_job ON generation_job_clusters(job_id);
CREATE INDEX IF NOT EXISTS idx_job_clusters_cluster ON generation_job_clusters(cluster_id);
CREATE INDEX IF NOT EXISTS idx_thumbnails_job ON thumbnails(job_id);
CREATE INDEX IF NOT EXISTS idx_generated_titles_video ON generated_titles(video_id);
CREATE INDEX IF NOT EXISTS idx_generated_descriptions_video ON generated_descriptions(video_id);

-- =============================================================================
-- TRIGGERS FOR UPDATED_AT
-- =============================================================================

-- A new path (its directory moved) is not activity on the video
CREATE TRIGGER IF NOT EXISTS update_videos_timestamp
AFTER UPDATE ON videos
WHEN NEW.filepath IS OLD.filepath
BEGIN
    UPDATE videos SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
END;
