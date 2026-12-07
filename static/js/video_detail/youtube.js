/**
 * Video Detail Page - YouTube Tab
 * ================================
 * The video on the owner's channel. Once it is linked to its channel video,
 * the owner picks a generated title, a description, one of the video's
 * thumbnails and, for a private video, when it comes out; nothing changes on
 * YouTube until they confirm what the review shows. A video that is not on
 * the channel is linked to it, or uploaded with the same steps plus its
 * channel and who sees it (services/youtube_upload.py): the upload is a task
 * of the queue, shown here while it runs. Without a connected channel the tab
 * stays, its controls disabled.
 */

import { state } from './state.js';

const TITLE_MAX = 100;              // YouTube's limits (services/youtube_publish.py)
const DESCRIPTION_MAX_BYTES = 5000;
const TITLES_SHOWN = 3;             // The rest behind "See the N titles"
const THUMBNAILS_PAGE = 24;
const EXCERPT_CHARS = 110;
// An upload queued or running holds the video; it can be cancelled until YouTube has it
const UPLOAD_ACTIVE = ['pending', 'uploading', 'stopping', 'processing'];
const UPLOAD_CANCELLABLE = ['pending', 'uploading'];
const PRIVACY_ICONS = { private: 'lock', unlisted: 'eye-off', public: 'globe', schedule: 'calendar' };

const tab = {
    page: null,          // GET /api/youtube/videos/{id}: link, suggestion, sends, upload
    current: undefined,  // The channel video as YouTube has it now: undefined while read, null when it cannot be
    thumbnails: [],      // The video's thumbnails, newest first
    thumbnailsTotal: 0,
    allTitles: false,
    choice: null,        // What the owner picked; drawn from the defaults when the tab is first shown
    open: false,         // The tab is showing (YouTube is only read then)
    sending: false,      // A send (or the start of an upload) is on its way: the form waits
    channels: null,      // The connected channels last seen (their ids), to read their uploads when they change
    mode: null,          // An unlinked video: 'link' it to its channel video or 'upload' it
    options: null,       // The upload channel's playlists, categories, languages and defaults: {channelId, data, error}
};

const element = (id) => document.getElementById(id);
const connected = () => Boolean(window.YouTube.get()?.channels.length);
const activeUpload = () => (UPLOAD_ACTIVE.includes(tab.page?.upload?.status) ? tab.page.upload : null);
const videoName = () => (state.video ? ThumbnailApp.formatVideoName(state.video.filename) : '');

// =========================================================================
// SETUP AND LOADING
// =========================================================================

export function init() {
    const form = element('youtubeForm');
    form.addEventListener('change', onFormChange);
    form.addEventListener('input', onFormInput);
    form.addEventListener('click', onFormClick);
    form.addEventListener('submit', (e) => {
        e.preventDefault();
        review();
    });
    element('panel-youtube').addEventListener('click', (e) => {
        const action = e.target.closest('[data-youtube-action]')?.dataset.youtubeAction;
        if (action === 'pick') openPicker();
        else if (action === 'suggestion-yes') link(tab.page.suggestion.youtube_video_id, tab.page.suggestion.title);
        else if (action === 'suggestion-no') refuseSuggestion();
        else if (action === 'retry') loadCurrent();
        else if (action === 'retry-options') {
            tab.options = null;
            render();
        } else if (action === 'cancel-upload') window.TaskQueue.confirmCancelTask('upload', activeUpload().id);
    });
    element('youtubeUnlinked').addEventListener('change', (e) => {
        if (e.target.name !== 'youtubeMode') return;
        tab.mode = e.target.value;
        render();
    });
    window.TaskQueue.subscribe(onTaskEvent);
    setupPicker();

    document.addEventListener('youtube:changed', ({ detail }) => onChannelsChanged(detail));
    // Titles and descriptions generated, starred or read meanwhile
    document.addEventListener('titles:changed', () => { if (tab.choice) renderChoice(renderTitles); });
    document.addEventListener('descriptions:changed', () => { if (tab.choice) renderChoice(renderDescriptions); });
    // Settings › YouTube saved other upload defaults
    document.addEventListener('youtube:defaults-changed', ({ detail }) => onDefaultsChanged(detail));
    // They may have arrived before this module ran (youtube.js tells when they fail)
    window.YouTube.ready.then(status => { if (tab.channels === null) onChannelsChanged(status); }, () => {});
    loadPage();
}

/**
 * A channel's upload defaults were saved in Settings: the fields of the upload
 * form that are still on the old ones take the new ones.
 */
function onDefaultsChanged({ channelId, previous, defaults }) {
    const choice = tab.choice;
    if (choice?.kind !== 'upload' || choice.optionsFor !== channelId) return;
    const fields = { privacy: 'privacy', playlistId: 'playlist_id', madeForKids: 'made_for_kids', language: 'language', categoryId: 'category_id' };
    for (const [field, key] of Object.entries(fields)) {
        if (choice[field] === previous[key]) choice[field] = defaults[key];
    }
    if (choice.tagsText === previous.tags.join(', ')) choice.tagsText = defaults.tags.join(', ');
    // YouTube needs a category: without one, it is picked here
    if (!choice.categoryId) choice.ownExtras = true;
    render();
}

/**
 * Channels were connected or disconnected. A channel this page has not seen
 * gets its uploads read (a channel connected again has none: disconnecting
 * forgot them), which may also link this video by its file name.
 */
async function onChannelsChanged(status) {
    renderTabMarks();
    const key = status.channels.map(channel => channel.channel_id).sort().join(',');
    if (key !== tab.channels) {
        tab.channels = key;
        if (key) {
            try {
                await window.YouTube.sync();
            } catch (error) {
                ThumbnailApp.showToast(t('youtube.sync_failed', { error: error.message }), 'error');
            }
        }
    }
    await loadPage();
    if (tab.open) loadCurrent();
}

/** The upload of this video advanced (its progress here) or ended (the tab as it is now). */
function onTaskEvent(eventType, task) {
    if (eventType === 'tasks_snapshot') {
        const upload = (task?.tasks ?? []).find(item => item.type === 'upload' && item.video_id === state.videoId);
        if (upload) onUploadProgress(upload);
        return;
    }
    if (task?.type !== 'upload' || task.video_id !== state.videoId) return;
    if (eventType === 'task_started' || eventType === 'task_progress') {
        onUploadProgress(task);
    } else if (['task_completed', 'task_error', 'task_cancelled'].includes(eventType)) {
        loadPage().then(() => { if (tab.open) loadCurrent(); });
    }
}

function onUploadProgress(task) {
    if (!tab.page) return;
    const upload = tab.page.upload;
    if (upload?.id !== task.id) {
        // Started from elsewhere (another tab of the app): the tab as it is now
        loadPage();
        return;
    }
    upload.status = task.status;
    if (task.bytes_total) {
        upload.bytes_sent = task.bytes_sent;
        upload.bytes_total = task.bytes_total;
    }
    if (activeUpload()) renderUploadProgress(upload);
}

/** The tab was shown: read again what YouTube has, and the video's thumbnails. */
export function show() {
    tab.open = true;
    loadPage().then(loadCurrent);
    loadThumbnails();
}

/** The tab was hidden. */
export function hide() {
    tab.open = false;
}

async function loadPage() {
    try {
        const response = await fetch(`/api/youtube/videos/${state.videoId}`);
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        tab.page = await response.json();
    } catch (error) {
        showError(t('youtube.tab.load_failed', { error: error.message }));
        return;
    }
    renderTabMarks();
    render();
}

async function loadCurrent() {
    if (!tab.page?.link || !connected()) {
        tab.current = null;
        render();
        return;
    }
    tab.current = undefined;
    render();
    try {
        const response = await fetch(`/api/youtube/videos/${state.videoId}/current`);
        if (!response.ok) throw await apiError(response);
        tab.current = await response.json();
    } catch (error) {
        tab.current = null;
        showError(t('youtube.tab.read_failed', { error: error.message }), true);
        render();
        return;
    }
    showError('');
    render();
}

/** Google's refusal; when it no longer accepts the channel's permission, also how to fix it. */
async function apiError(response) {
    const detail = await ThumbnailApp.readApiError(response);
    return new Error(response.status === 401 ? `${detail}. ${t('youtube.tab.reconnect')}` : detail);
}

/** The video's thumbnails, newest first: one more page, or again as many as shown (at least a page). */
async function loadThumbnails(more = false) {
    const skip = more ? tab.thumbnails.length : 0;
    const limit = more ? THUMBNAILS_PAGE : Math.max(THUMBNAILS_PAGE, tab.thumbnails.length);
    try {
        const response = await fetch(`/api/thumbnails/video/${state.videoId}?sort=recent&limit=${limit}&skip=${skip}`);
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        const data = await response.json();
        tab.thumbnails = more ? tab.thumbnails.concat(data.thumbnails) : data.thumbnails;
        tab.thumbnailsTotal = data.total;
    } catch (error) {
        showError(t('youtube.tab.thumbnails_failed', { error: error.message }));
        return;
    }
    if (tab.choice) {
        const choice = tab.choice;
        // The one chosen was deleted: YouTube keeps its own
        if (!tab.thumbnails.some(thumbnail => thumbnail.id === choice.thumbnailId)) {
            choice.thumbnailId = null;
            choice.keepThumbnail = true;
        }
        // Until the owner says otherwise: the newest for an upload or when YouTube lacks new ones
        if (!choice.thumbnailChosen) {
            choice.thumbnailId = tab.thumbnails[0]?.id ?? null;
            choice.keepThumbnail = choice.thumbnailId === null || (choice.kind === 'update' && !tab.page.link?.pending);
        }
        renderThumbnails();
        renderSide();
        renderSubmit();
    }
}

function showError(message, retry = false) {
    const box = element('youtubeError');
    box.classList.toggle('hidden', !message);
    box.innerHTML = message
        ? `${escapeHtml(message)}${retry ? ` <button type="button" class="link-btn" data-youtube-action="retry">${escapeHtml(t('youtube.tab.retry'))}</button>` : ''}`
        : '';
}

// =========================================================================
// WHAT THE OWNER CHOSE
// =========================================================================

/** Generated titles, starred first, without repeats. */
function titleOptions() {
    const titles = [];
    state.titles.forEach((title, index) => {
        if (!title) return;
        titles.push({ text: typeof title === 'string' ? title : title.text, starred: state.selectedTitles.has(index) });
    });
    titles.sort((a, b) => Number(b.starred) - Number(a.starred));
    const seen = new Set();
    return titles.filter(title => !seen.has(title.text) && seen.add(title.text));
}

function descriptionOptions() {
    return state.descriptions.filter(Boolean).map(description => typeof description === 'string' ? description : description.text);
}

/**
 * The first choice. For a linked video ('update'): a starred title, the newest
 * thumbnail when YouTube lacks new ones, everything else as it is. For a new
 * upload ('upload'): a starred title or else the first generated one (or the
 * file's name to write over), the first description, the newest thumbnail and,
 * once the channel's options arrive, its upload defaults. Title and
 * description follow what arrives (titles generated or starred meanwhile)
 * until the owner picks one.
 */
/** @param {string} kind - 'upload' (a new upload) or 'update' (the linked video, or what it would be) */
function defaultChoice(kind) {
    const upload = kind === 'upload';
    const thumbnailId = tab.thumbnails[0]?.id ?? null;
    return {
        kind,
        title: 'keep',
        titleText: '',
        titleWritten: '',
        titleChosen: false,
        description: 'keep',
        descriptionText: '',
        descriptionWritten: '',
        descriptionChosen: false,
        thumbnailId,
        keepThumbnail: thumbnailId === null || (!upload && !tab.page.link?.pending),
        thumbnailChosen: false,
        schedule: 'keep',
        publishAt: '',
        // A new upload only
        channelId: window.YouTube.get()?.channels[0]?.channel_id ?? null,
        optionsFor: null,  // The channel whose defaults filled what follows
        privacy: 'private',  // private | unlisted | public | schedule (private until publishAt)
        playlistId: null,
        madeForKids: false,
        language: null,
        categoryId: null,
        tagsText: '',
        ownExtras: false,  // Language, category and tags changed for this video only
    };
}

function chosenTitle() {
    const choice = tab.choice;
    if (choice.title === 'generated') return choice.titleText;
    if (choice.title === 'write') return choice.titleWritten;
    return null;
}

function chosenDescription() {
    const choice = tab.choice;
    if (choice.description === 'generated') return choice.descriptionText;
    if (choice.description === 'write') return choice.descriptionWritten;
    return null;
}

function chosenThumbnail() {
    if (tab.choice.keepThumbnail) return null;
    return tab.thumbnails.find(thumbnail => thumbnail.id === tab.choice.thumbnailId) ?? null;
}

/** YouTube's way of writing a date: UTC, whole seconds. */
function youtubeDate(localValue) {
    return new Date(localValue).toISOString().replace(/\.\d{3}Z$/, 'Z');
}

/** The local value of a datetime-local input for an ISO date. */
function localInputValue(iso) {
    const date = new Date(iso);
    const pad = (number) => String(number).padStart(2, '0');
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

/** The send the choice makes: only what differs from what YouTube has. */
function plannedSend() {
    const current = tab.current;
    const body = {};
    const title = chosenTitle();
    if (title !== null && title !== current.title) body.title = title;
    const description = chosenDescription();
    if (description !== null && description !== current.description) body.description = description;
    const thumbnail = chosenThumbnail();
    if (thumbnail) body.thumbnail_id = thumbnail.id;
    if (current.privacy_status === 'private') {
        const schedule = tab.choice.schedule;
        if (schedule === 'now') {
            body.schedule = 'now';
        } else if (schedule === 'private' && current.publish_at) {
            body.schedule = 'private';
        } else if (schedule === 'at' && tab.choice.publishAt && youtubeDate(tab.choice.publishAt) !== current.publish_at) {
            body.schedule = 'at';
            body.publish_at = youtubeDate(tab.choice.publishAt);
        }
    }
    return body;
}

/** Why a release date cannot be used, or null. */
function dateProblem(localValue) {
    if (!localValue) return t('api.errors.youtube_send.date_missing');
    if (new Date(localValue) <= new Date()) return t('api.errors.youtube_send.date_passed');
    return null;
}

/** Why the choice cannot be sent (or uploaded) as it is, or null. */
function problem() {
    const title = chosenTitle();
    if (title !== null) {
        if (!title.trim()) return t('api.errors.youtube_send.title_empty');
        if (title.length > TITLE_MAX) return t('api.errors.youtube_send.title_too_long', { count: title.length, max: TITLE_MAX });
        if (/[<>]/.test(title)) return t('api.errors.youtube_send.title_brackets');
    }
    const description = chosenDescription();
    if (description !== null) {
        if (bytes(description) > DESCRIPTION_MAX_BYTES) return t('api.errors.youtube_send.description_too_long', { max: DESCRIPTION_MAX_BYTES });
        if (/[<>]/.test(description)) return t('api.errors.youtube_send.description_brackets');
    }
    const choice = tab.choice;
    if (choice.kind === 'upload') {
        if (!tab.options?.data) return t(tab.options?.error ? 'youtube.upload.options_wait' : 'youtube.upload.options_reading');
        if (choice.privacy === 'schedule' && dateProblem(choice.publishAt)) return dateProblem(choice.publishAt);
        if (!choice.categoryId) return t('youtube.upload.category_missing');
        return null;
    }
    if (tab.current?.privacy_status === 'private' && choice.schedule === 'at') return dateProblem(choice.publishAt);
    return null;
}

const bytes = (text) => new TextEncoder().encode(text).length;

// =========================================================================
// RENDERING
// =========================================================================

/** The tab's lock without a channel, its dot while there are thumbnails to send, and the header chip. */
function renderTabMarks() {
    element('youtubeTabLock').classList.toggle('hidden', connected());
    const link = tab.page?.link;
    element('youtubeTabDot').classList.toggle('hidden', !link?.pending);
    const chip = element('videoMetaYouTube');
    chip.classList.toggle('hidden', !link);
    chip.innerHTML = link ? window.YouTube.statusChip(link) + window.YouTube.sendChip(link) : '';
}

function render() {
    if (!tab.page) return;
    const isConnected = connected();
    const link = tab.page.link;
    const upload = activeUpload();
    element('youtubeConnect').classList.toggle('hidden', isConnected);
    // Disabled, saying why, while the app has no OAuth client
    if (window.YouTube.get()) element('youtubeConnectAction').innerHTML = window.YouTube.connectLink(t('youtube.connect'), true);
    element('youtubeUploadProgress').classList.toggle('hidden', !upload);
    if (upload) renderUploadProgress(upload);
    renderUploadFailed();

    // Not on the channel: link it or upload it (linking first when a channel video has its name)
    const unlinked = isConnected && !link && !upload;
    if (unlinked && !tab.mode) tab.mode = tab.page.suggestion ? 'link' : 'upload';
    element('youtubeUnlinked').classList.toggle('hidden', !unlinked);
    document.querySelectorAll('input[name="youtubeMode"]').forEach(input => {
        input.checked = input.value === tab.mode;
        input.closest('.youtube-mode').classList.toggle('is-on', input.checked);
    });
    renderSuggestion(unlinked ? tab.page.suggestion : null);
    const uploadForm = unlinked && tab.mode === 'upload';

    // Without a channel the steps show what will be possible, disabled
    element('youtubeWorkspace').classList.toggle('hidden', Boolean(upload) || (unlinked && !uploadForm));
    element('youtubeFields').disabled = !isConnected || tab.sending || (!uploadForm && !tab.current);
    element('youtubeChannelStep').classList.toggle('hidden', !uploadForm);
    element('youtubeDescriptionStep').classList.toggle('hidden', !isConnected);
    element('youtubeScheduleStep').classList.toggle('hidden', !isConnected || uploadForm);
    element('youtubeVisibilityStep').classList.toggle('hidden', !uploadForm);
    element('youtubeFields').querySelectorAll(':scope > .form-step:not(.hidden) .step-number').forEach((number, index) => {
        number.textContent = String(index + 1);
    });
    element('youtubeThumbnailHint').textContent = t(uploadForm ? 'youtube.upload.thumbnail_hint' : 'youtube.tab.thumbnail_hint');
    element('youtubeReviewBtn').innerHTML = uploadForm
        ? `${ThumbnailApp.icon('upload')}<span>${escapeHtml(t('youtube.upload.review'))}</span>`
        : `${ThumbnailApp.icon('send')}<span>${escapeHtml(t('youtube.tab.review'))}</span>`;
    element('youtubeNowSection').classList.toggle('hidden', !isConnected || uploadForm);
    element('youtubeSendsSection').classList.toggle('hidden', !link);
    element('youtubeUploadSection').classList.toggle('hidden', !uploadForm);

    // The choice starts from what the owner has when they first look (a title starred meanwhile).
    // Without a channel, the disabled steps are those of a linked video
    if (!tab.open) return;
    const kind = uploadForm ? 'upload' : 'update';
    if (tab.choice?.kind !== kind) tab.choice = defaultChoice(kind);
    renderLinked();
    renderTitles();
    renderDescriptions();
    renderThumbnails();
    if (uploadForm) {
        renderChannel();
        // Before its step: another channel's playlists are not shown while this one's load
        loadUploadOptions();
        renderVisibility();
    } else {
        renderSchedule();
    }
    renderSide();
    renderSubmit();
}

/** One step again, and what follows from it: the preview and the button. */
function renderChoice(step) {
    step();
    renderSide();
    renderSubmit();
}

function renderSuggestion(suggestion) {
    element('youtubeSuggestion').classList.toggle('hidden', !suggestion);
    if (suggestion) element('youtubeSuggestionText').textContent = t('youtube.card.suggestion', { title: suggestion.title });
}

/** "28 dic a las 17:00" (with the year when it is not this one). */
function dateTime(iso) {
    const date = new Date(iso);
    const options = { day: 'numeric', month: 'short' };
    if (date.getFullYear() !== new Date().getFullYear()) options.year = 'numeric';
    return t('youtube.tab.date_time', {
        date: date.toLocaleDateString(getLanguage(), options),
        time: date.toLocaleTimeString(getLanguage(), { hour: '2-digit', minute: '2-digit' }),
    });
}

/** How the video is published: "Privado · sale el 28 dic a las 17:00", "Publicado"... */
function publication({ privacy_status: privacy, publish_at: publishAt }) {
    if (privacy === 'private' && publishAt) return t('youtube.tab.private_until', { date: dateTime(publishAt) });
    return t(`youtube.card.${privacy}`);
}

function renderLinked() {
    const box = element('youtubeLinked');
    const link = tab.page.link;
    box.classList.toggle('hidden', !link);
    if (!link) return;
    const current = tab.current;
    const title = current?.title ?? link.title ?? link.youtube_video_id;
    const facts = [];
    if (current) facts.push(publication(current));
    facts.push(t(`youtube.tab.linked_by_${link.linked_by}`));
    box.innerHTML = `
        ${current?.thumbnail_url ? `<img src="${escapeHtml(current.thumbnail_url)}" alt="">` : '<span class="youtube-linked-thumb"></span>'}
        <div class="youtube-linked-text">
            <span class="youtube-linked-label">${escapeHtml(t('youtube.tab.linked_label'))}</span>
            <strong>${escapeHtml(title)}</strong>
            <span class="form-hint">${escapeHtml(facts.join(' · '))}</span>
        </div>
        <div class="youtube-linked-actions">
            <a class="btn btn-secondary btn-small" href="${window.YouTube.watchUrl(link.youtube_video_id)}" target="_blank" rel="noopener">
                ${ThumbnailApp.icon('external', 'icon-sm')}<span>${escapeHtml(t('youtube.card.view'))}</span></a>
            ${connected() ? `<button type="button" class="link-btn" data-youtube-action="pick">${escapeHtml(t('youtube.tab.change_link'))}</button>` : ''}
        </div>
    `;
}

function choiceRow(name, value, checked, content, extra = '') {
    return `
        <label class="youtube-choice${checked ? ' is-on' : ''}">
            <input type="radio" name="${name}" value="${escapeHtml(value)}" ${checked ? 'checked' : ''}>
            <span class="youtube-choice-text">${content}${extra}</span>
        </label>
    `;
}

function counter(count, max, key) {
    return `<small class="form-hint youtube-count${count > max ? ' form-warning' : ''}">${escapeHtml(t(key, { count, max }))}</small>`;
}

function renderTitles() {
    const box = element('youtubeTitles');
    const choice = tab.choice;
    const options = titleOptions();
    if (!choice.titleChosen) {
        const title = options.find(item => item.starred) ?? (choice.kind === 'upload' ? options[0] : undefined);
        choice.title = title ? 'generated' : choice.kind === 'upload' ? 'write' : 'keep';
        choice.titleText = title?.text ?? '';
        if (choice.title === 'write') choice.titleWritten = videoName();
    }
    if (choice.title === 'generated' && !options.some(title => title.text === choice.titleText)) {
        choice.title = choice.kind === 'upload' ? 'write' : 'keep';
    }
    const selectedIndex = options.findIndex(title => title.text === choice.titleText);
    const shown = tab.allTitles || selectedIndex >= TITLES_SHOWN ? options : options.slice(0, TITLES_SHOWN);
    const currentTitle = tab.current?.title ?? tab.page.link?.title;

    const rows = shown.map((title, index) => {
        const checked = choice.title === 'generated' && title.text === choice.titleText;
        const star = title.starred ? `<span class="youtube-star" title="${escapeHtml(t('youtube.tab.starred'))}">${ThumbnailApp.icon('star', 'icon-sm')}</span>` : '';
        return choiceRow('youtubeTitle', `generated:${index}`, checked, escapeHtml(title.text) + star,
            checked ? counter(title.text.length, TITLE_MAX, 'youtube.tab.title_count') : '');
    });
    const writing = choice.title === 'write';
    rows.push(choiceRow('youtubeTitle', 'write', writing, `<span class="youtube-choice-muted">${escapeHtml(t('youtube.tab.title_write'))}</span>`,
        writing ? `<input type="text" class="input" id="youtubeTitleWritten" value="${escapeHtml(choice.titleWritten)}"
                         aria-label="${escapeHtml(t('youtube.tab.title_write'))}">${counter(choice.titleWritten.length, TITLE_MAX, 'youtube.tab.title_count')}` : ''));
    if (tab.page.link) {
        const keep = currentTitle ? t('youtube.tab.title_keep', { title: currentTitle }) : t('youtube.tab.title_keep_unknown');
        rows.push(choiceRow('youtubeTitle', 'keep', choice.title === 'keep', `<span class="youtube-choice-muted">${escapeHtml(keep)}</span>`));
    }

    box.innerHTML = `
        <p class="step-hint">${escapeHtml(t(options.length ? 'youtube.tab.titles_hint' : 'youtube.tab.titles_none'))}
            ${options.length ? '' : `<button type="button" class="link-btn" data-goto-tab="texts">${escapeHtml(t('youtube.tab.titles_generate'))}</button>`}</p>
        <div class="youtube-choices" role="radiogroup" aria-label="${escapeHtml(t('youtube.tab.step_title'))}">${rows.join('')}</div>
        ${shown.length < options.length ? `<button type="button" class="link-btn youtube-more" data-youtube-form="all-titles">${escapeHtml(t('youtube.tab.titles_all', { count: options.length }))}</button>` : ''}
    `;
}

function excerpt(text) {
    const flat = text.replace(/\s+/g, ' ').trim();
    return flat.length > EXCERPT_CHARS ? `${flat.slice(0, EXCERPT_CHARS)}…` : flat;
}

function renderDescriptions() {
    const box = element('youtubeDescriptions');
    const choice = tab.choice;
    const options = descriptionOptions();
    if (!choice.descriptionChosen && choice.kind === 'upload') choice.description = options.length ? 'generated' : 'none';
    if (!options.includes(choice.descriptionText)) choice.descriptionText = options[0] ?? '';
    if (choice.description === 'generated' && !options.length) choice.description = choice.kind === 'upload' ? 'none' : 'keep';
    const current = tab.current;

    let keepHint = '';
    if (current) {
        const count = current.description.length.toLocaleString(getLanguage());
        keepHint = !current.description
            ? t('youtube.tab.description_keep_empty')
            : t(options.includes(current.description) ? 'youtube.tab.description_keep_same' : 'youtube.tab.description_keep_other',
                { excerpt: excerpt(current.description), count });
    }
    const generatedList = choice.description === 'generated' ? `
        <div class="youtube-choices youtube-subchoices" role="radiogroup">
            ${options.map((text, index) => choiceRow('youtubeDescriptionPick', String(index), text === choice.descriptionText,
                `<span class="youtube-excerpt">${escapeHtml(excerpt(text))}</span>`)).join('')}
        </div>` : '';
    const written = choice.descriptionWritten;
    const writeBox = choice.description === 'write' ? `
        <textarea class="input" id="youtubeDescriptionWritten" rows="8" aria-label="${escapeHtml(t('youtube.tab.description_write'))}">${escapeHtml(written)}</textarea>
        ${counter(bytes(written), DESCRIPTION_MAX_BYTES, 'youtube.tab.description_count')}` : '';

    box.innerHTML = `
        <div class="youtube-choices" role="radiogroup" aria-label="${escapeHtml(t('youtube.tab.step_description'))}">
            ${choice.kind === 'upload'
                ? choiceRow('youtubeDescription', 'none', choice.description === 'none', escapeHtml(t('youtube.upload.description_none')))
                : choiceRow('youtubeDescription', 'keep', choice.description === 'keep', escapeHtml(t('youtube.tab.description_keep')),
                    keepHint ? `<small class="form-hint">${escapeHtml(keepHint)}</small>` : '')}
            ${options.length
                ? choiceRow('youtubeDescription', 'generated', choice.description === 'generated',
                    escapeHtml(t(choice.kind === 'upload' ? 'youtube.upload.description_generated' : 'youtube.tab.description_generated')), generatedList)
                : `<p class="form-hint youtube-choice-none">${escapeHtml(t('youtube.tab.descriptions_none'))}
                       <button type="button" class="link-btn" data-goto-tab="texts">${escapeHtml(t('youtube.tab.descriptions_generate'))}</button></p>`}
            ${choiceRow('youtubeDescription', 'write', choice.description === 'write', escapeHtml(t('youtube.tab.description_write')), writeBox)}
        </div>
    `;
}

function renderThumbnails() {
    const box = element('youtubeThumbnails');
    const choice = tab.choice;
    if (!tab.thumbnails.length) {
        box.innerHTML = `<p class="step-empty">${escapeHtml(t('youtube.tab.thumbnails_none'))}
            <button type="button" class="link-btn" data-goto-tab="generate">${escapeHtml(t('youtube.tab.thumbnails_generate'))}</button></p>`;
        return;
    }
    box.innerHTML = `
        <div class="youtube-picks">
            ${tab.thumbnails.map((thumbnail, index) => {
                const on = !choice.keepThumbnail && thumbnail.id === choice.thumbnailId;
                return `<button type="button" class="youtube-pick${on ? ' is-on' : ''}" data-thumbnail-id="${thumbnail.id}" aria-pressed="${on}"
                                aria-label="${escapeHtml(t('youtube.tab.thumbnail_label', { number: index + 1 }))}">
                    <img src="/api/thumbnails/${thumbnail.id}?width=320" alt="" loading="lazy" decoding="async">
                    <span class="youtube-pick-check" aria-hidden="true">${ThumbnailApp.icon('check', 'icon-sm')}</span>
                </button>`;
            }).join('')}
        </div>
        ${tab.thumbnails.length < tab.thumbnailsTotal
            ? `<button type="button" class="link-btn youtube-more" data-youtube-form="more-thumbnails">${escapeHtml(t('youtube.tab.thumbnails_more', { count: tab.thumbnailsTotal - tab.thumbnails.length }))}</button>`
            : ''}
        <label class="toggle-row youtube-keep-thumbnail">
            <input type="checkbox" id="youtubeKeepThumbnail" ${choice.keepThumbnail ? 'checked' : ''}>
            <span class="toggle-label">${escapeHtml(t(choice.kind === 'upload' ? 'youtube.upload.thumbnail_none' : 'youtube.tab.thumbnail_keep'))}</span>
        </label>
    `;
}

function renderSchedule() {
    const box = element('youtubeSchedule');
    const current = tab.current;
    if (current === undefined) {
        box.innerHTML = `<p class="step-empty">${escapeHtml(t('youtube.tab.reading'))}</p>`;
        return;
    }
    if (!current) {
        box.innerHTML = '';
        return;
    }
    if (current.privacy_status !== 'private') {
        box.innerHTML = `<p class="step-empty">${escapeHtml(t(`youtube.tab.schedule_${current.privacy_status}`))}</p>`;
        return;
    }
    const choice = tab.choice;
    // Private without a date is no longer a change once it has no date (a send that got through)
    if (choice.schedule === 'private' && !current.publish_at) choice.schedule = 'keep';
    if (!choice.publishAt) choice.publishAt = current.publish_at ? localInputValue(current.publish_at) : '';
    const keep = current.publish_at
        ? t('youtube.tab.schedule_keep_at', { date: dateTime(current.publish_at) })
        : t('youtube.tab.schedule_keep_private');
    const dateInput = choice.schedule === 'at'
        ? `<input type="datetime-local" class="input youtube-date" id="youtubePublishAt" value="${escapeHtml(choice.publishAt)}"
                  aria-label="${escapeHtml(t('youtube.tab.schedule_date'))}">`
        : '';
    box.innerHTML = `
        <div class="youtube-choices" role="radiogroup" aria-label="${escapeHtml(t('youtube.tab.step_schedule'))}">
            ${choiceRow('youtubeSchedule', 'keep', choice.schedule === 'keep', escapeHtml(keep))}
            ${choiceRow('youtubeSchedule', 'at', choice.schedule === 'at',
                escapeHtml(t(current.publish_at ? 'youtube.tab.schedule_change' : 'youtube.tab.schedule_set')), dateInput)}
            ${choiceRow('youtubeSchedule', 'now', choice.schedule === 'now', escapeHtml(t('youtube.tab.schedule_now')))}
            ${current.publish_at ? choiceRow('youtubeSchedule', 'private', choice.schedule === 'private', escapeHtml(t('youtube.tab.schedule_private'))) : ''}
        </div>
    `;
}

/** The side panel: how the video will look, how it is now, what the app sent. */
function renderSide() {
    const current = tab.current;
    const thumbnail = chosenThumbnail();
    if (tab.choice.kind === 'upload') {
        const choice = tab.choice;
        const channel = window.YouTube.get()?.channels.find(item => item.channel_id === choice.channelId);
        renderPreview(thumbnail && `/api/thumbnails/${thumbnail.id}?width=640`, chosenTitle() ?? '', channel,
            [channel?.title, uploadPublication(choice)]);
        return;
    }
    const image = thumbnail ? `/api/thumbnails/${thumbnail.id}?width=640` : current?.thumbnail_url;
    const title = chosenTitle() ?? current?.title ?? tab.page.link?.title ?? '';
    const channel = window.YouTube.get()?.channels.find(item => item.channel_id === current?.channel_id);
    renderPreview(image, title, channel, [current?.channel_title, current && previewPublication(current)]);

    element('youtubeNow').innerHTML = current ? `
        <div class="youtube-now">
            ${current.thumbnail_url ? `<img src="${escapeHtml(current.thumbnail_url)}" alt="">` : ''}
            <div>
                <span class="youtube-now-title">${escapeHtml(current.title)}</span>
                <span class="form-hint">${escapeHtml(t('youtube.tab.now_facts', {
                    description: current.description.length.toLocaleString(getLanguage()),
                    tags: t('youtube.tab.tags', { count: current.tag_count }),
                }))}</span>
            </div>
        </div>` : `<p class="form-hint">${escapeHtml(t(current === undefined ? 'youtube.tab.reading' : 'youtube.tab.now_unknown'))}</p>`;

    const sends = tab.page.sends;
    element('youtubeSends').innerHTML = sends.length
        ? `<ol class="youtube-sends">${sends.map(send => `
            <li>
                <span class="youtube-send-date">${escapeHtml(ThumbnailApp.formatDate(send.sent_at))}</span>
                <span>${escapeHtml(describeSend(send.changes))}</span>
            </li>`).join('')}</ol>`
        : `<p class="form-hint">${escapeHtml(t('youtube.tab.sends_none'))}</p>`;
}

/** How the video will look on YouTube: its thumbnail, title, channel and facts. */
function renderPreview(image, title, channel, facts) {
    const duration = element('videoMetaDuration').querySelector('span').textContent;
    element('youtubePreview').innerHTML = `
        <div class="youtube-preview-image">
            ${image ? `<img src="${escapeHtml(image)}" alt="">` : ''}
            ${duration ? `<span class="video-duration">${escapeHtml(duration)}</span>` : ''}
        </div>
        <div class="youtube-preview-info">
            ${channel?.thumbnail_url ? `<img class="youtube-preview-avatar" src="${escapeHtml(channel.thumbnail_url)}" alt="">` : ''}
            <div><strong>${escapeHtml(title)}</strong><span class="form-hint">${escapeHtml(facts.filter(Boolean).join(' · '))}</span></div>
        </div>
    `;
}

/** The preview's line after the channel: what the schedule chosen makes of it. */
function previewPublication(current) {
    const body = plannedSend();
    if (body.schedule === 'now') return t('youtube.card.public');
    if (body.schedule === 'private') return t('youtube.card.private');
    const publishAt = body.publish_at ?? current.publish_at;
    if (current.privacy_status === 'private' && publishAt) return t('youtube.tab.premieres', { date: dateTime(publishAt) });
    return t(`youtube.card.${current.privacy_status}`);
}

function describeSend(changes) {
    return Object.keys(changes).map(field => {
        const change = changes[field];
        if (field === 'title') return t('youtube.tab.sent_title', { title: change.after });
        if (field === 'upload') {
            return t('youtube.tab.sent_upload', {
                title: change.title,
                publication: publication({ privacy_status: change.privacy, publish_at: change.publish_at }),
            });
        }
        if (field === 'schedule') return t('youtube.tab.sent_schedule', { publication: publication(change.after) });
        return t(`youtube.tab.sent_${field}`);
    }).join(' · ');
}

function changedFields(body) {
    return ['title', 'description', 'thumbnail_id', 'schedule']
        .filter(field => field in body)
        .map(field => t(`youtube.send.fields.${field === 'thumbnail_id' ? 'thumbnail' : field}`));
}

function renderSubmit() {
    const button = element('youtubeReviewBtn');
    const note = element('youtubeReviewNote');
    if (tab.sending) {
        button.disabled = true;
        note.textContent = t(tab.choice.kind === 'upload' ? 'youtube.upload.starting' : 'youtube.tab.sending');
        return;
    }
    if (tab.choice.kind === 'upload' && connected()) {
        const reason = problem();
        button.disabled = Boolean(reason);
        note.textContent = reason ?? t('youtube.upload.note', { file: state.video?.filename ?? '' });
        note.parentElement.classList.toggle('form-warning', Boolean(reason));
        return;
    }
    if (!tab.current) {
        button.disabled = true;
        note.textContent = t('youtube.tab.review_note');
        return;
    }
    const reason = problem();
    const fields = reason ? [] : changedFields(plannedSend());
    button.disabled = Boolean(reason) || !fields.length;
    note.textContent = reason
        ?? (fields.length ? t('youtube.tab.review_changes', { fields: joinList(fields) }) : t('youtube.tab.review_nothing'));
    note.parentElement.classList.toggle('form-warning', Boolean(reason));
}

/** "título, descripción y miniatura" */
function joinList(items) {
    return new Intl.ListFormat(getLanguage(), { type: 'conjunction' }).format(items);
}

// =========================================================================
// FORM EVENTS
// =========================================================================

function onFormChange(e) {
    const target = e.target;
    const choice = tab.choice;
    if (target.name === 'youtubeTitle') {
        choice.titleChosen = true;
        if (target.value.startsWith('generated:')) {
            choice.title = 'generated';
            choice.titleText = titleOptions()[Number(target.value.split(':')[1])].text;
        } else {
            choice.title = target.value;
            // Writing starts from the title it has (a new upload: the file's name), to change a word or two
            if (choice.title === 'write' && !choice.titleWritten) {
                choice.titleWritten = choice.kind === 'upload' ? videoName() : tab.current?.title ?? '';
            }
        }
        renderTitles();
        if (choice.title === 'write') element('youtubeTitleWritten').focus();
    } else if (target.name === 'youtubeDescription') {
        choice.descriptionChosen = true;
        choice.description = target.value;
        if (choice.description === 'write' && !choice.descriptionWritten) choice.descriptionWritten = tab.current?.description ?? '';
        renderDescriptions();
        if (choice.description === 'write') element('youtubeDescriptionWritten').focus();
    } else if (target.name === 'youtubeDescriptionPick') {
        choice.descriptionChosen = true;
        choice.descriptionText = descriptionOptions()[Number(target.value)];
        renderDescriptions();
    } else if (target.name === 'youtubeSchedule') {
        choice.schedule = target.value;
        renderSchedule();
        if (choice.schedule === 'at') element('youtubePublishAt').focus();
    } else if (target.id === 'youtubeKeepThumbnail') {
        choice.keepThumbnail = target.checked;
        choice.thumbnailChosen = true;
        if (!choice.keepThumbnail && choice.thumbnailId === null) choice.thumbnailId = tab.thumbnails[0].id;
        renderThumbnails();
    } else if (target.id === 'youtubePublishAt' || target.id === 'youtubeUploadPublishAt') {
        choice.publishAt = target.value;
    } else if (target.id === 'youtubeChannelSelect') {
        // Its own playlists and defaults
        choice.channelId = target.value;
        render();
        return;
    } else if (target.name === 'youtubePrivacy') {
        choice.privacy = target.value;
        renderVisibility();
        if (choice.privacy === 'schedule') element('youtubeUploadPublishAt').focus();
    } else if (target.id === 'youtubePlaylist') {
        choice.playlistId = target.value || null;
    } else if (target.id === 'youtubeKids') {
        choice.madeForKids = target.value === 'true';
    } else if (target.id === 'youtubeLanguage') {
        choice.language = target.value || null;
    } else if (target.id === 'youtubeCategory') {
        choice.categoryId = target.value || null;
    } else {
        return;
    }
    renderSide();
    renderSubmit();
}

/** Typing: only the counters, the preview and the button follow (the field keeps its focus). */
function onFormInput(e) {
    const target = e.target;
    if (target.id === 'youtubeTitleWritten') {
        tab.choice.titleChosen = true;
        tab.choice.titleWritten = target.value;
        target.nextElementSibling.outerHTML = counter(target.value.length, TITLE_MAX, 'youtube.tab.title_count');
    } else if (target.id === 'youtubeDescriptionWritten') {
        tab.choice.descriptionChosen = true;
        tab.choice.descriptionWritten = target.value;
        target.nextElementSibling.outerHTML = counter(bytes(target.value), DESCRIPTION_MAX_BYTES, 'youtube.tab.description_count');
    } else if (target.id === 'youtubePublishAt' || target.id === 'youtubeUploadPublishAt') {
        tab.choice.publishAt = target.value;
    } else if (target.id === 'youtubeTags') {
        tab.choice.tagsText = target.value;
        return;
    } else {
        return;
    }
    renderSide();
    renderSubmit();
}

function onFormClick(e) {
    const pick = e.target.closest('.youtube-pick');
    const action = e.target.closest('[data-youtube-form]')?.dataset.youtubeForm;
    if (pick) {
        tab.choice.thumbnailId = Number(pick.dataset.thumbnailId);
        tab.choice.keepThumbnail = false;
        tab.choice.thumbnailChosen = true;
        renderThumbnails();
        renderSide();
        renderSubmit();
    } else if (action === 'all-titles') {
        tab.allTitles = true;
        renderTitles();
    } else if (action === 'more-thumbnails') {
        loadThumbnails(true);
    } else if (action === 'own-extras') {
        tab.choice.ownExtras = true;
        renderVisibility();
    }
}

// =========================================================================
// REVIEW AND SEND
// =========================================================================

async function review() {
    if (tab.sending || problem()) return;
    if (tab.choice.kind === 'upload') {
        reviewUpload();
        return;
    }
    if (!tab.current) return;
    const current = tab.current;
    const body = plannedSend();
    if (!Object.keys(body).length) return;

    const arrow = ThumbnailApp.icon('arrow-right', 'icon-sm');
    const rows = [];
    if ('title' in body) {
        rows.push(reviewRow(t('youtube.send.fields.title'), escapeHtml(current.title), escapeHtml(body.title)));
    }
    if ('description' in body) {
        rows.push(reviewRow(t('youtube.send.fields.description'),
            escapeHtml(current.description ? excerpt(current.description) : t('youtube.tab.description_empty')),
            escapeHtml(body.description ? excerpt(body.description) : t('youtube.tab.description_empty'))));
    }
    if ('thumbnail_id' in body) {
        rows.push(reviewRow(t('youtube.send.fields.thumbnail'),
            current.thumbnail_url ? `<img src="${escapeHtml(current.thumbnail_url)}" alt="">` : '',
            `<img src="/api/thumbnails/${body.thumbnail_id}?width=320" alt="">`, true));
    }
    let after = current;
    if ('schedule' in body) {
        after = body.schedule === 'now' ? { privacy_status: 'public', publish_at: null }
            : body.schedule === 'private' ? { privacy_status: 'private', publish_at: null }
            : { privacy_status: 'private', publish_at: body.publish_at };
        rows.push(reviewRow(t('youtube.send.fields.schedule'), escapeHtml(publication(current)), escapeHtml(publication(after))));
    }

    const same = ['title', 'description', 'thumbnail_id', 'schedule']
        .filter(field => !(field in body))
        .map(field => field === 'schedule'
            ? t('youtube.tab.review_same_schedule', { publication: lowerFirst(publication(current)) })
            : t(`youtube.send.fields.${field === 'thumbnail_id' ? 'thumbnail' : field}`));
    same.push(t('youtube.tab.kept_tags'), t('youtube.tab.kept_language'), t('youtube.tab.kept_category'));

    const note = after.privacy_status !== 'private'
        ? t(current.privacy_status === 'private' ? 'youtube.tab.review_goes_public' : 'youtube.tab.review_public')
        : after.publish_at ? t('youtube.tab.review_private_until', { date: dateTime(after.publish_at) })
        : t('youtube.tab.review_private');

    const confirmed = await ThumbnailApp.showModal({
        title: t('youtube.tab.review_title'),
        htmlMessage: `
            <div class="youtube-review">
                ${rows.join('').replaceAll('{arrow}', arrow)}
                <p class="youtube-review-same"><strong>${escapeHtml(t('youtube.tab.review_same'))}</strong> ${escapeHtml(joinList(same))}.</p>
                <p class="engine-line">${ThumbnailApp.icon('info', 'icon-sm')}<span>${escapeHtml(note)}</span></p>
            </div>
        `,
        confirmText: t('youtube.tab.send'),
    });
    if (confirmed) send({ ...body, youtube_video_id: current.youtube_video_id });
}

const lowerFirst = (text) => text.charAt(0).toLocaleLowerCase(getLanguage()) + text.slice(1);
const upperFirst = (text) => text.charAt(0).toLocaleUpperCase(getLanguage()) + text.slice(1);

function reviewRow(label, before, afterHtml, images = false) {
    return `
        <div class="youtube-review-row${images ? ' has-images' : ''}">
            <span class="youtube-review-label">${escapeHtml(label)}</span>
            <span class="youtube-review-change">
                <span class="youtube-review-before">${before}</span>{arrow}<span class="youtube-review-after">${afterHtml}</span>
            </span>
        </div>
    `;
}

async function send(body) {
    // Until YouTube is read again the form waits: a second send would go from what it had before
    tab.sending = true;
    render();
    try {
        const response = await fetch(`/api/youtube/videos/${state.videoId}/send`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!response.ok) throw await apiError(response);
        ThumbnailApp.showToast(t('youtube.tab.sent'), 'success');
        // YouTube has it now: sending it again would change nothing
        if ('thumbnail_id' in body) tab.choice.keepThumbnail = true;
        if ('schedule' in body) {
            tab.choice.schedule = 'keep';
            tab.choice.publishAt = '';
        }
    } catch (error) {
        ThumbnailApp.showToast(t('youtube.tab.send_failed', { error: error.message }), 'error');
    }
    // What got through (all, part or nothing) is what YouTube has now
    try {
        await loadPage();
        await loadCurrent();
    } finally {
        tab.sending = false;
        render();
    }
}

// =========================================================================
// UPLOADING A NEW VIDEO
// =========================================================================

/** The channel's playlists, categories and languages, read once per channel; its defaults fill the choice. */
async function loadUploadOptions() {
    const choice = tab.choice;
    const channelId = choice.channelId;
    if (tab.options?.channelId !== channelId) {
        const options = { channelId, data: undefined, error: null };
        tab.options = options;
        try {
            options.data = await window.YouTube.uploadOptions(channelId);
        } catch (error) {
            options.error = error.message;
        }
        if (tab.options === options) render();
        return;
    }
    // Apply the cached defaults to each new form, without resetting an owner's edits on rerender.
    const defaults = tab.options.data?.defaults;
    if (defaults && choice.optionsFor !== channelId) {
        Object.assign(choice, {
            optionsFor: channelId,
            privacy: defaults.privacy,
            playlistId: defaults.playlist_id,
            madeForKids: defaults.made_for_kids,
            language: defaults.language,
            categoryId: defaults.category_id,
            tagsText: defaults.tags.join(', '),
            // YouTube needs a category: without one to start with, it is picked here
            ownExtras: !defaults.category_id,
        });
    }
}

function renderChannel() {
    const channels = window.YouTube.get().channels;
    const choice = tab.choice;
    // A channel disconnected meanwhile: the first one left
    if (!channels.some(channel => channel.channel_id === choice.channelId)) choice.channelId = channels[0].channel_id;
    const items = channels.map(channel => ({
        id: channel.channel_id,
        title: channel.handle ? `${channel.title} (${channel.handle})` : channel.title,
    }));
    element('youtubeChannel').innerHTML = `
        <div class="youtube-channel-row">
            ${window.YouTube.optionSelect('youtubeChannelSelect', items, choice.channelId)}
            ${window.YouTube.connectLink(t('youtube.upload.connect_other'), false)}
        </div>
        <p class="step-hint">${escapeHtml(t('youtube.upload.channel_hint'))}</p>
    `;
}

/** Who sees it and when, its playlist, whether it is for kids, and language, category and tags. */
function renderVisibility() {
    const box = element('youtubeVisibility');
    const options = tab.options;
    if (!options?.data) {
        box.innerHTML = options?.error
            ? `<p class="form-hint form-warning">${escapeHtml(t('youtube.upload.options_failed', { error: options.error }))}
                   <button type="button" class="link-btn" data-youtube-action="retry-options">${escapeHtml(t('youtube.tab.retry'))}</button></p>`
            : `<p class="step-empty">${escapeHtml(t('youtube.upload.options_reading'))}</p>`;
        return;
    }
    const data = options.data;
    const choice = tab.choice;
    const privacy = Object.keys(PRIVACY_ICONS).map(value => `
        <label class="option-chip">
            <input type="radio" name="youtubePrivacy" value="${value}" ${choice.privacy === value ? 'checked' : ''}>
            ${ThumbnailApp.icon(PRIVACY_ICONS[value], 'icon-sm')}<span>${escapeHtml(t(`youtube.upload.privacy_${value}`))}</span>
        </label>`).join('');
    const date = choice.privacy === 'schedule' ? `
        <label class="field youtube-upload-date"><span class="field-label">${escapeHtml(t('youtube.upload.schedule_date'))}</span>
            <input type="datetime-local" class="input" id="youtubeUploadPublishAt" value="${escapeHtml(choice.publishAt)}"></label>` : '';
    const kids = [false, true].map(value => `
        <option value="${value}" ${choice.madeForKids === value ? 'selected' : ''}>${escapeHtml(t(value ? 'common.yes' : 'common.no'))}</option>`).join('');
    const field = (label, control, wide = false) => `
        <label class="field${wide ? ' is-wide' : ''}"><span class="field-label">${escapeHtml(label)}</span>${control}</label>`;
    let extras;
    if (choice.ownExtras) {
        extras = `<div class="youtube-fields-grid">
            ${field(t('youtube.defaults.language'), window.YouTube.optionSelect('youtubeLanguage', data.languages, choice.language, t('youtube.defaults.no_language')))}
            ${field(t('youtube.defaults.category'), window.YouTube.optionSelect('youtubeCategory', data.categories, choice.categoryId, t('youtube.defaults.no_category')))}
            ${field(t('youtube.defaults.tags'), `<input type="text" class="input" id="youtubeTags" value="${escapeHtml(choice.tagsText)}"
                placeholder="${escapeHtml(t('youtube.defaults.tags_placeholder'))}">`, true)}
        </div>`;
    } else {
        const summary = [
            data.languages.find(item => item.id === choice.language)?.name,
            data.categories.find(item => item.id === choice.categoryId)?.title,
            t('youtube.tab.tags', { count: window.YouTube.parseTags(choice.tagsText).length }),
        ].filter(Boolean).join(' · ');
        extras = `<p class="step-hint">${escapeHtml(t(data.suggested ? 'youtube.upload.extras_suggested' : 'youtube.upload.extras_saved', { summary }))}
            <button type="button" class="link-btn" data-youtube-form="own-extras">${escapeHtml(t('youtube.upload.extras_change'))}</button></p>`;
    }
    box.innerHTML = `
        <div class="option-chips" role="radiogroup" aria-label="${escapeHtml(t('youtube.upload.step_visibility'))}">${privacy}</div>
        <p class="step-hint youtube-privacy-hint">${escapeHtml(t(`youtube.upload.privacy_${choice.privacy}_hint`))}</p>
        ${date}
        <div class="youtube-fields-grid">
            ${field(t('youtube.defaults.playlist'), window.YouTube.optionSelect('youtubePlaylist', data.playlists, choice.playlistId, t('youtube.defaults.no_playlist')))}
            ${field(t('youtube.defaults.kids'), `<select class="select" id="youtubeKids">${kids}</select>`)}
        </div>
        ${extras}
    `;
}

/** "Privado", "Oculto", "Público" or "se estrena el 28 dic a las 17:00" for a new upload. */
function uploadPublication(choice) {
    if (choice.privacy !== 'schedule') return t(`youtube.card.${choice.privacy}`);
    if (dateProblem(choice.publishAt)) return t('youtube.card.private');
    return t('youtube.tab.premieres', { date: dateTime(choice.publishAt) });
}

/** What POST .../upload gets. */
function plannedUpload() {
    const choice = tab.choice;
    const scheduled = choice.privacy === 'schedule';
    return {
        channel_id: choice.channelId,
        title: chosenTitle(),
        description: chosenDescription() ?? '',
        thumbnail_id: chosenThumbnail()?.id ?? null,
        privacy: scheduled ? 'private' : choice.privacy,
        publish_at: scheduled ? youtubeDate(choice.publishAt) : null,
        playlist_id: choice.playlistId,
        made_for_kids: choice.madeForKids,
        category_id: choice.categoryId,
        language: choice.language,
        tags: window.YouTube.parseTags(choice.tagsText),
    };
}

async function reviewUpload() {
    const body = plannedUpload();
    const uncertain = tab.page.unverified_uploads;
    if (uncertain.length) {
        const channels = window.YouTube.get().channels;
        const attempts = uncertain.map(({ channel_id, title }) =>
            (channels.find(channel => channel.channel_id === channel_id)?.title ?? channel_id) + ' — ' + title);
        const checked = await ThumbnailApp.showModal({
            title: t('youtube.upload.verify_title'),
            message: t('youtube.upload.verify_message', { attempts: attempts.join(', ') }),
            confirmText: t('youtube.upload.verified_missing'),
        });
        if (!checked) return;
        body.checked_upload_ids = uncertain.map(attempt => attempt.id);
    }
    const data = tab.options.data;
    const channel = window.YouTube.get().channels.find(item => item.channel_id === body.channel_id);
    const extras = [
        data.languages.find(item => item.id === body.language)?.name,
        data.categories.find(item => item.id === body.category_id)?.title,
        body.tags.length ? body.tags.join(', ') : t('youtube.tab.tags', { count: 0 }),
    ].filter(Boolean).join(' · ');
    const rows = [
        [t('youtube.upload.review_file'), escapeHtml(state.video.filename)],
        [t('youtube.upload.step_channel'), escapeHtml(channel.title)],
        [t('youtube.send.fields.title'), escapeHtml(body.title)],
        [t('youtube.send.fields.description'), escapeHtml(body.description ? excerpt(body.description) : t('youtube.tab.description_empty'))],
        [t('youtube.send.fields.thumbnail'), body.thumbnail_id
            ? `<img src="/api/thumbnails/${body.thumbnail_id}?width=320" alt="">`
            : escapeHtml(t('youtube.upload.no_thumbnail'))],
        [t('youtube.upload.step_visibility'), escapeHtml(upperFirst(uploadPublication(tab.choice)))],
        [t('youtube.defaults.playlist'), escapeHtml(data.playlists.find(item => item.id === body.playlist_id)?.title ?? t('youtube.defaults.no_playlist'))],
        [t('youtube.defaults.kids'), escapeHtml(t(body.made_for_kids ? 'common.yes' : 'common.no'))],
        [t('youtube.upload.review_extras'), escapeHtml(extras)],
    ];
    const confirmed = await ThumbnailApp.showModal({
        title: t('youtube.upload.review_title'),
        htmlMessage: `
            <div class="youtube-review">
                ${rows.map(([label, value]) => `
                    <div class="youtube-review-row">
                        <span class="youtube-review-label">${escapeHtml(label)}</span>
                        <span class="youtube-review-value">${value}</span>
                    </div>`).join('')}
                <p class="engine-line">${ThumbnailApp.icon('info', 'icon-sm')}<span>${escapeHtml(t('youtube.upload.review_note'))}</span></p>
            </div>
        `,
        confirmText: t('youtube.upload.start'),
    });
    if (confirmed) startUpload(body);
}

async function startUpload(body) {
    tab.sending = true;
    render();
    try {
        const response = await fetch(`/api/youtube/videos/${state.videoId}/upload`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!response.ok) throw await apiError(response);
        tab.page.upload = await response.json();
        ThumbnailApp.showToast(t('youtube.upload.queued'), 'success');
    } catch (error) {
        ThumbnailApp.showToast(t('youtube.upload.start_failed', { error: error.message }), 'error');
    } finally {
        tab.sending = false;
        render();
    }
}

function renderUploadProgress(upload) {
    const channel = window.YouTube.get()?.channels.find(item => item.channel_id === upload.channel_id);
    const percent = upload.bytes_total ? Math.floor(upload.bytes_sent * 100 / upload.bytes_total) : 0;
    element('youtubeUploadTitle').textContent = t(`youtube.upload.progress_${upload.status}`, {
        title: upload.request.title,
        channel: channel?.title ?? upload.channel_id,
    });
    element('youtubeUploadBar').style.width = `${upload.status === 'processing' ? 100 : percent}%`;
    element('youtubeUploadState').textContent = upload.status === 'uploading' && upload.bytes_total
        ? t('youtube.upload.progress_bytes', {
            sent: ThumbnailApp.formatBytes(upload.bytes_sent),
            total: ThumbnailApp.formatBytes(upload.bytes_total),
            percent,
        })
        : t(`youtube.upload.progress_${upload.status}_hint`);
    element('youtubeUploadCancel').classList.toggle('hidden', !UPLOAD_CANCELLABLE.includes(upload.status));
    element('youtubeUploadKeepsGoing').classList.toggle('hidden', upload.status === 'stopping');
}

/**
 * Why the last upload did not go through, while it matters: the video is
 * still not on the channel, or the upload is the last thing the app sent to it.
 */
function renderUploadFailed() {
    const upload = tab.page.upload;
    const link = tab.page.link;
    const last = tab.page.sends.find(send => send.youtube_video_id === upload?.youtube_video_id);
    const shown = upload?.status === 'error'
        && (!link || (link.youtube_video_id === upload.youtube_video_id && (!last || 'upload' in last.changes)));
    const box = element('youtubeUploadFailed');
    box.classList.toggle('hidden', !shown);
    box.textContent = shown ? t('youtube.upload.failed', { error: upload.error_message }) : '';
}

// =========================================================================
// LINKING
// =========================================================================

// Channel videos the picker lists at most: the search finds the rest
const PICKER_LIMIT = 100;
// The picker's newest listing: an older search that answers late is dropped
let pickerRequest = 0;

function setupPicker() {
    const picker = element('youtubePicker');
    picker.addEventListener('click', (e) => {
        const item = e.target.closest('.youtube-picker-item');
        if (item) {
            picker.classList.remove('visible');
            link(item.dataset.youtubeVideoId, item.dataset.title);
        } else if (e.target.closest('[data-youtube-picker="cancel"]') || e.target === picker) {
            picker.classList.remove('visible');
        }
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && picker.classList.contains('visible')) picker.classList.remove('visible');
    });
    element('youtubePickerSearch').addEventListener('input', ThumbnailApp.debounce(loadPicker, 300));
}

async function openPicker() {
    const picker = element('youtubePicker');
    const list = element('youtubePickerList');
    const search = element('youtubePickerSearch');
    search.value = '';
    // Refresh once, then search the local library even if YouTube is unavailable.
    search.disabled = true;
    picker.classList.add('visible');
    list.innerHTML = `<div class="loading">${escapeHtml(t('common.loading'))}</div>`;
    // The server only reads them when its last read is old
    try {
        const synced = await window.YouTube.sync();
        if (synced.changed) loadPage();
    } catch (error) {
        ThumbnailApp.showToast(t('youtube.sync_failed', { error: error.message }), 'warning');
    }
    search.disabled = false;
    search.focus();
    await loadPicker();
}

function pickerWarning(message) {
    element('youtubePickerList').innerHTML = `<p class="form-hint form-warning">${escapeHtml(message)}</p>`;
}

// The channel videos no local video has, with what is typed in their title (the server searches)
async function loadPicker() {
    const search = element('youtubePickerSearch').value.trim();
    const request = ++pickerRequest;
    const params = new URLSearchParams({ filter: 'only_youtube', sort: 'upcoming', limit: PICKER_LIMIT });
    if (search) params.set('search', search);
    let listing;
    try {
        const response = await fetch(`/api/youtube/channel-videos?${params}`);
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        listing = await response.json();
    } catch (error) {
        if (request === pickerRequest) pickerWarning(error.message);
        return;
    }
    if (request === pickerRequest) renderPicker(listing, search);
}

function renderPicker({ videos, total, counts }, search) {
    const list = element('youtubePickerList');
    if (!videos.length) {
        const empty = search ? 'no_match' : counts.all === 0 ? 'none' : 'all_linked';
        list.innerHTML = `<p class="form-hint">${escapeHtml(t('youtube.picker.' + empty))}</p>`;
        return;
    }
    const more = total - videos.length;
    list.innerHTML = videos.map(video => `
            <button type="button" class="youtube-picker-item" data-youtube-video-id="${escapeHtml(video.youtube_video_id)}"
                    data-title="${escapeHtml(video.title)}">
                ${video.thumbnail_url ? `<img src="${escapeHtml(video.thumbnail_url)}" alt="" loading="lazy">` : '<span class="youtube-picker-thumb"></span>'}
                <span class="youtube-picker-text">
                    <strong>${escapeHtml(video.title)}</strong>
                    <span class="youtube-picker-meta">${window.YouTube.statusChip(video, { linkedTo: false })}</span>
                </span>
            </button>
        `).join('')
        + (more > 0 ? `<p class="form-hint">${escapeHtml(t('youtube.picker.more', { count: more }))}</p>` : '');
}

async function link(youtubeVideoId, title) {
    try {
        const response = await fetch(`/api/youtube/links/${state.videoId}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ youtube_video_id: youtubeVideoId }),
        });
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
    } catch (error) {
        ThumbnailApp.showToast(t('youtube.card.link_failed', { error: error.message }), 'error');
        return;
    }
    ThumbnailApp.showToast(t('youtube.tab.linked_done', { title }), 'success');
    tab.choice = null;
    await loadPage();
    await loadCurrent();
}

async function refuseSuggestion() {
    try {
        const response = await fetch(`/api/youtube/links/${state.videoId}`, { method: 'DELETE' });
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
    } catch (error) {
        ThumbnailApp.showToast(t('youtube.card.unlink_failed', { error: error.message }), 'error');
        return;
    }
    await loadPage();
}
