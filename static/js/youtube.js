/**
 * YouTube channels
 * ================
 * The channels connected in Settings > YouTube (GET /api/youtube), shown in
 * the header's YouTube button and in that settings section, and shared with
 * the pages through window.YouTube: `ready` resolves with the status, `get()`
 * returns it, and every change dispatches "youtube:changed" on document with
 * the status as its detail.
 *
 * Connecting opens Google in a tab of its own (/youtube/connect); when a
 * channel connects, that tab tells the app's other tabs through the "youtube"
 * BroadcastChannel ({connected: id}), and so does a disconnection
 * ({disconnected: id}). Opening Settings reads each channel again from YouTube
 * (once per page, or again after a failed read), which also tells whether
 * Google still accepts its permission.
 *
 * Settings > YouTube also holds what a channel's new uploads start with
 * (services/youtube_upload.py); each change is saved at once.
 */

(function () {
    const headerButton = document.getElementById('youtubeHeaderBtn');
    const channelsBox = document.getElementById('settingsYouTubeChannels');
    const uploadGroup = document.getElementById('settingsYouTubeUpload');
    const uploadBox = document.getElementById('settingsYouTubeUploadFields');
    const tabs = new BroadcastChannel('youtube');

    // GET /api/youtube: configured, client_file, channels
    let status = null;
    // channel_id -> 'checking' | 'ok' | {error, reconnect}
    const checks = new Map();

    const channelKey = () => status?.channels.map(channel => channel.channel_id).join(',');

    async function load() {
        const response = await fetch('/api/youtube');
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        const before = channelKey();
        status = await response.json();
        render();
        // Settings open (its channels are on screen): its upload defaults follow a channel connected or gone
        if (before !== undefined && channelKey() !== before && channelsBox.offsetParent) renderUploadDefaults();
        document.dispatchEvent(new CustomEvent('youtube:changed', { detail: status }));
        return status;
    }

    const ready = load();
    ready.catch(error => ThumbnailApp.showToast(t('youtube.load_failed', { error: error.message }), 'error'));

    // =====================================================================
    // RENDERING
    // =====================================================================

    function formatCount(value) {
        return Number(value).toLocaleString(getLanguage());
    }

    function avatar(channel, size = '') {
        if (channel.thumbnail_url) {
            return `<img class="youtube-avatar ${size}" src="${escapeHtml(channel.thumbnail_url)}" alt="" referrerpolicy="no-referrer">`;
        }
        return `<span class="youtube-avatar youtube-avatar-empty ${size}">${ThumbnailApp.icon('youtube')}</span>`;
    }

    function needsReconnect(channel) {
        return checks.get(channel.channel_id)?.reconnect === true;
    }

    function renderHeader() {
        const channels = status?.channels ?? [];
        if (!channels.length) {
            headerButton.innerHTML = `${ThumbnailApp.icon('youtube')}<span>${escapeHtml(t('youtube.header_label'))}</span>`
                + `<span class="youtube-header-state">${escapeHtml(t('youtube.header_off'))}</span>`;
            headerButton.title = t('youtube.header_hint_off');
            return;
        }
        const broken = channels.filter(needsReconnect);
        const name = channels.length === 1 ? channels[0].title : t('youtube.header_channels', { count: channels.length });
        headerButton.innerHTML = `${avatar(channels[0], 'youtube-avatar-sm')}<span>${escapeHtml(name)}</span>`
            + `<span class="youtube-header-dot${broken.length ? ' is-warning' : ''}"></span>`;
        headerButton.title = broken.length
            ? t('youtube.header_hint_reconnect', { channels: broken.map(channel => channel.title).join(', ') })
            : t('youtube.header_hint_on', { channels: channels.map(channel => channel.title).join(', ') });
    }

    function connectLink(label, primary) {
        if (!status.configured) {
            return `<button type="button" class="btn ${primary ? 'btn-primary' : 'btn-secondary btn-small'}" disabled
                title="${escapeHtml(t('youtube.not_configured_short'))}">${ThumbnailApp.icon('youtube')}<span>${escapeHtml(label)}</span></button>`;
        }
        return `<a class="btn ${primary ? 'btn-primary' : 'btn-secondary btn-small'}" href="/youtube/connect" target="_blank">`
            + `${ThumbnailApp.icon('youtube')}<span>${escapeHtml(label)}</span></a>`;
    }

    function channelState(channel) {
        const check = checks.get(channel.channel_id);
        if (check === 'checking') {
            return `<span class="youtube-chip">${ThumbnailApp.icon('loader', 'icon-spin')}${escapeHtml(t('youtube.checking'))}</span>`;
        }
        if (check?.reconnect) {
            return `<span class="youtube-chip is-warning">${ThumbnailApp.icon('alert')}${escapeHtml(t('youtube.needs_reconnect'))}</span>`;
        }
        if (check?.error) {
            return `<span class="youtube-chip is-warning">${ThumbnailApp.icon('alert')}${escapeHtml(t('youtube.check_failed'))}</span>`;
        }
        return `<span class="youtube-chip is-on">${ThumbnailApp.icon('check')}${escapeHtml(t('youtube.connected'))}</span>`;
    }

    function channelFacts(channel) {
        const facts = [];
        if (channel.handle) facts.push(channel.handle);
        if (channel.subscriber_count != null) {
            facts.push(t('youtube.subscribers', { count: channel.subscriber_count, number: formatCount(channel.subscriber_count) }));
        }
        if (channel.video_count != null) {
            facts.push(t('youtube.videos', { count: channel.video_count, number: formatCount(channel.video_count) }));
        }
        return facts.join(' · ');
    }

    function channelCard(channel) {
        const check = checks.get(channel.channel_id);
        const longUploads = channel.long_uploads_status === 'allowed' ? t('youtube.long_uploads_allowed')
            : channel.long_uploads_status ? t('youtube.long_uploads_not_allowed') : '';
        const problem = check?.error ? `<p class="form-hint youtube-channel-error">${escapeHtml(check.error)}</p>` : '';
        const reconnect = check?.reconnect ? connectLink(t('youtube.reconnect'), false) : '';
        return `
            <div class="youtube-channel" data-channel-id="${escapeHtml(channel.channel_id)}">
                ${avatar(channel, 'youtube-avatar-lg')}
                <div class="youtube-channel-info">
                    <div class="youtube-channel-name"><strong>${escapeHtml(channel.title)}</strong>${channelState(channel)}</div>
                    <span class="form-hint">${escapeHtml(channelFacts(channel))}</span>
                    ${longUploads ? `<span class="form-hint">${escapeHtml(longUploads)}</span>` : ''}
                    ${problem}
                </div>
                <div class="youtube-channel-actions">
                    ${reconnect}
                    <a class="btn btn-secondary btn-small" href="https://studio.youtube.com/channel/${encodeURIComponent(channel.channel_id)}"
                       target="_blank" rel="noopener">${ThumbnailApp.icon('external', 'icon-sm')}<span>${escapeHtml(t('youtube.open_studio'))}</span></a>
                    <button type="button" class="btn btn-ghost btn-small" data-youtube-disconnect="${escapeHtml(channel.channel_id)}">
                        ${escapeHtml(t('youtube.disconnect'))}</button>
                </div>
            </div>`;
    }

    function renderSettings() {
        if (!status.channels.length) {
            const reason = status.configured ? t('youtube.connect_info') : t('youtube.not_configured', { path: status.client_file });
            channelsBox.innerHTML = `
                <div class="youtube-channel is-empty">
                    <span class="youtube-avatar youtube-avatar-lg youtube-avatar-empty">${ThumbnailApp.icon('youtube')}</span>
                    <div class="youtube-channel-info">
                        <strong>${escapeHtml(t('youtube.no_channel'))}</strong>
                        <span class="form-hint">${escapeHtml(reason)}</span>
                    </div>
                    ${connectLink(t('youtube.connect'), true)}
                </div>`;
            return;
        }
        channelsBox.innerHTML = status.channels.map(channelCard).join('')
            + `<div class="youtube-channels-foot">${connectLink(t('youtube.connect_another'), false)}`
            + `<span class="form-hint">${escapeHtml(t('youtube.confirm_info'))}</span></div>`;
    }

    function render() {
        renderHeader();
        renderSettings();
    }

    // =====================================================================
    // ACTIONS
    // =====================================================================

    async function check(channel) {
        checks.set(channel.channel_id, 'checking');
        render();
        let result;
        try {
            const response = await fetch(`/api/youtube/channels/${encodeURIComponent(channel.channel_id)}/check`, { method: 'POST' });
            result = response.ok
                ? await response.json()
                : { error: await ThumbnailApp.readApiError(response), reconnect: response.status === 401 };
        } catch (error) {
            result = { error: error.message, reconnect: false };
        }
        // Disconnected (or connected again) meanwhile: its state is not this read's any more
        if (checks.get(channel.channel_id) !== 'checking') return;
        if (result.error) {
            checks.set(channel.channel_id, result);
        } else {
            checks.set(channel.channel_id, 'ok');
            status.channels = status.channels.map(item => item.channel_id === result.channel_id ? result : item);
        }
        render();
        document.dispatchEvent(new CustomEvent('youtube:changed', { detail: status }));
    }

    // Channels not read yet in this page, or whose last read failed
    function checkPending() {
        for (const channel of status.channels) {
            if (!checks.has(channel.channel_id) || checks.get(channel.channel_id).error) check(channel);
        }
    }

    async function disconnect(channelId) {
        const channel = status.channels.find(item => item.channel_id === channelId);
        const confirmed = await ThumbnailApp.showModal({
            title: t('youtube.disconnect_title', { channel: channel.title }),
            message: t('youtube.disconnect_text'),
            type: 'warning',
            confirmText: t('youtube.disconnect'),
        });
        if (!confirmed) return;
        try {
            const response = await fetch(`/api/youtube/channels/${encodeURIComponent(channelId)}`, { method: 'DELETE' });
            if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
            checks.delete(channelId);
            // Its saved defaults went with it
            optionsRead.delete(channelId);
            tabs.postMessage({ disconnected: channelId });
            await load();
        } catch (error) {
            ThumbnailApp.showToast(t('youtube.disconnect_failed', { error: error.message }), 'error');
            return;
        }
        ThumbnailApp.showToast(t('youtube.disconnected', { channel: channel.title }), 'success');
    }

    // =====================================================================
    // EVENTS
    // =====================================================================

    channelsBox.addEventListener('click', (e) => {
        const button = e.target.closest('[data-youtube-disconnect]');
        if (button) disconnect(button.dataset.youtubeDisconnect);
    });

    function showLoadError(error) {
        ThumbnailApp.showToast(t('youtube.load_failed', { error: error.message }), 'error');
    }

    document.addEventListener('settings:opened', () => load().then(() => {
        checkPending();
        renderUploadDefaults();
    }).catch(showLoadError));

    // Another tab connected a channel (Google's tab, which has just read it) or disconnected one
    tabs.addEventListener('message', ({ data }) => {
        if (data.connected) checks.set(data.connected, 'ok');
        if (data.disconnected) {
            checks.delete(data.disconnected);
            optionsRead.delete(data.disconnected);
        }
        load().catch(showLoadError);
    });

    // =====================================================================
    // CHANNEL VIDEOS (services/youtube_videos.py)
    // =====================================================================

    /**
     * Read the channels' uploads again if the last read is old (the server
     * decides), or now with force, and link local videos by file name.
     * @param {Object} [options]
     * @param {boolean} [options.force=false] - Read them even if the last read is recent
     * @param {string} [options.channel] - Read only this channel's
     * @returns {Promise<{changed: boolean, linked: number, unlinked: number}>}
     */
    async function sync({ force = false, channel = null } = {}) {
        const params = new URLSearchParams({ force });
        if (channel) params.set('channel', channel);
        const response = await fetch(`/api/youtube/sync?${params}`, { method: 'POST' });
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        const result = await response.json();
        if (result.errors?.length) {
            ThumbnailApp.showToast(t('youtube.sync_failed', { error: result.errors.join(' · ') }), 'warning');
        }
        return result;
    }

    function watchUrl(youtubeVideoId) {
        return `https://www.youtube.com/watch?v=${encodeURIComponent(youtubeVideoId)}`;
    }

    function formatPublishDate(iso) {
        const date = new Date(iso);
        const options = { day: 'numeric', month: 'short' };
        if (date.getFullYear() !== new Date().getFullYear()) options.year = 'numeric';
        return date.toLocaleDateString(getLanguage(), options);
    }

    /**
     * The chip that says how a linked video is on YouTube: scheduled (with its
     * date), public, unlisted or private; just "On YouTube" while its channel
     * is not connected (nothing read of it).
     * @param {Object} link - A video's youtube.link from the library listing
     * @param {Object} [options]
     * @param {boolean} [options.linkedTo=true] - Say in its tooltip which channel video it is linked to
     */
    function statusChip(link, { linkedTo = true } = {}) {
        if (!link.privacy_status) {
            return `<span class="youtube-chip" title="${escapeHtml(t('youtube.card.linked_unread'))}">`
                + `${ThumbnailApp.icon('youtube')}${escapeHtml(t('youtube.card.linked'))}</span>`;
        }
        const look = link.privacy_status === 'private' && link.publish_at
            ? ['is-info', 'calendar', t('youtube.card.scheduled', { date: formatPublishDate(link.publish_at) })]
            : {
                public: ['is-on', 'youtube', t('youtube.card.public')],
                unlisted: ['', 'eye-off', t('youtube.card.unlisted')],
                private: ['', 'lock', t('youtube.card.private')],
            }[link.privacy_status];
        if (!look) throw new Error(`Unknown YouTube privacy status: ${link.privacy_status}`);
        const [tone, iconName, label] = look;
        const tooltip = linkedTo ? ` title="${escapeHtml(t('youtube.card.linked_to', { title: link.title }))}"` : '';
        return `<span class="youtube-chip ${tone}"${tooltip}>${ThumbnailApp.icon(iconName)}${escapeHtml(label)}</span>`;
    }

    /**
     * The chip that says whether a linked video has thumbnails YouTube has not
     * got ("To send") or the app already sent it what it has ("Sent"); '' for neither.
     * @param {Object} link - A video's youtube.link from the library listing
     */
    function sendChip(link) {
        if (link.pending) {
            return `<span class="youtube-chip is-primary" title="${escapeHtml(t('youtube.card.pending_hint'))}">`
                + `${ThumbnailApp.icon('send')}${escapeHtml(t('youtube.card.pending'))}</span>`;
        }
        if (link.sent) {
            return `<span class="youtube-chip is-on">${ThumbnailApp.icon('check')}${escapeHtml(t('youtube.card.sent'))}</span>`;
        }
        return '';
    }

    // =====================================================================
    // UPLOAD DEFAULTS (services/youtube_upload.py)
    // =====================================================================

    // channel_id -> Promise of GET .../upload-options: read once per page
    const optionsRead = new Map();
    // Channel whose upload defaults Settings shows
    let defaultsChannel = null;

    /**
     * The country YouTube's categories are read for: the browser's ("es-ES" -> ES), or the
     * app language's when the browser names none or a wider region ("es-419" -> ES).
     */
    function region() {
        const browser = new Intl.Locale(navigator.language).maximize().region;
        return /^[A-Z]{2}$/.test(browser ?? '') ? browser : new Intl.Locale(getLanguage()).maximize().region;
    }

    /**
     * What a channel's upload form offers: playlists, categories, languages and its defaults.
     * @returns {Promise<{categories, languages, playlists, defaults, suggested}>}
     */
    function uploadOptions(channelId) {
        if (!optionsRead.has(channelId)) {
            const params = new URLSearchParams({ region: region(), language: getLanguage() });
            const read = fetch(`/api/youtube/channels/${encodeURIComponent(channelId)}/upload-options?${params}`)
                .then(async (response) => {
                    if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
                    return response.json();
                });
            // A failed read is tried again next time
            read.catch(() => optionsRead.delete(channelId));
            optionsRead.set(channelId, read);
        }
        return optionsRead.get(channelId);
    }

    async function saveUploadDefaults(channelId, defaults) {
        const response = await fetch(`/api/youtube/channels/${encodeURIComponent(channelId)}/upload-defaults`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(defaults),
        });
        if (!response.ok) throw new Error(await ThumbnailApp.readApiError(response));
        const options = await uploadOptions(channelId);
        const previous = options.defaults;
        options.defaults = defaults;
        options.suggested = false;
        // An upload form open in this page takes them where it was still on the old ones
        document.dispatchEvent(new CustomEvent('youtube:defaults-changed', { detail: { channelId, previous, defaults } }));
    }

    /** "vlog, receta rápida" -> ["vlog", "receta rápida"] */
    function parseTags(text) {
        return text.split(',').map(tag => tag.trim()).filter(Boolean);
    }

    /** A select of the upload options (playlists, languages, categories). */
    function optionSelect(id, items, selected, emptyLabel) {
        const empty = emptyLabel === undefined ? '' : `<option value="">${escapeHtml(emptyLabel)}</option>`;
        return `<select class="select" id="${id}">${empty}${items.map(item => `
            <option value="${escapeHtml(item.id)}" ${item.id === selected ? 'selected' : ''}>${escapeHtml(item.title ?? item.name)}</option>`).join('')}
        </select>`;
    }

    async function renderUploadDefaults() {
        const channels = status.channels;
        uploadGroup.classList.toggle('hidden', !channels.length);
        if (!channels.length) return;
        if (!channels.some(channel => channel.channel_id === defaultsChannel)) defaultsChannel = channels[0].channel_id;
        const channelId = defaultsChannel;
        uploadBox.innerHTML = `<p class="form-hint">${ThumbnailApp.icon('loader', 'icon-spin icon-sm')} ${escapeHtml(t('youtube.defaults.reading'))}</p>`;
        let options;
        try {
            options = await uploadOptions(channelId);
        } catch (error) {
            uploadBox.innerHTML = `<p class="form-hint form-warning">${escapeHtml(t('youtube.defaults.read_failed', { error: error.message }))}</p>`;
            return;
        }
        if (channelId !== defaultsChannel) return;
        const values = options.defaults;
        const privacy = ['private', 'unlisted', 'public'].map(value => `
            <label class="option-chip">
                <input type="radio" name="settingsYouTubePrivacy" value="${value}" ${values.privacy === value ? 'checked' : ''}>
                ${ThumbnailApp.icon({ private: 'lock', unlisted: 'eye-off', public: 'globe' }[value], 'icon-sm')}<span>${escapeHtml(t(`youtube.upload.privacy_${value}`))}</span>
            </label>`).join('');
        const kids = [false, true].map(value => `
            <label class="option-chip">
                <input type="radio" name="settingsYouTubeKids" value="${value}" ${values.made_for_kids === value ? 'checked' : ''}>
                <span>${escapeHtml(t(value ? 'common.yes' : 'common.no'))}</span>
            </label>`).join('');
        uploadBox.innerHTML = `
            ${channels.length > 1 ? `<label class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.channel'))}</span>
                ${optionSelect('settingsYouTubeDefaultsChannel', channels.map(channel => ({ id: channel.channel_id, title: channel.title })), channelId)}</label>` : ''}
            ${options.suggested ? `<p class="form-hint" id="settingsYouTubeSuggested">${escapeHtml(t('youtube.defaults.suggested'))}</p>` : ''}
            <div class="youtube-fields-grid">
                <div class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.privacy'))}</span><div class="option-chips">${privacy}</div></div>
                <label class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.playlist'))}</span>
                    ${optionSelect('settingsYouTubePlaylist', options.playlists, values.playlist_id, t('youtube.defaults.no_playlist'))}</label>
                <label class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.language'))}</span>
                    ${optionSelect('settingsYouTubeLanguage', options.languages, values.language, t('youtube.defaults.no_language'))}</label>
                <div class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.kids'))}</span><div class="option-chips">${kids}</div></div>
                <label class="field"><span class="field-label">${escapeHtml(t('youtube.defaults.category'))}</span>
                    ${optionSelect('settingsYouTubeCategory', options.categories, values.category_id, t('youtube.defaults.no_category'))}</label>
                <label class="field is-wide"><span class="field-label">${escapeHtml(t('youtube.defaults.tags'))}</span>
                    <input type="text" class="input" id="settingsYouTubeTags" value="${escapeHtml(values.tags.join(', '))}"
                           placeholder="${escapeHtml(t('youtube.defaults.tags_placeholder'))}"></label>
            </div>
            <p class="form-hint" id="settingsYouTubeDefaultsState" role="status"></p>`;
    }

    async function onUploadDefaultsChange(e) {
        if (e.target.id === 'settingsYouTubeDefaultsChannel') {
            defaultsChannel = e.target.value;
            renderUploadDefaults();
            return;
        }
        const value = (id) => document.getElementById(id).value;
        const checked = (name) => uploadBox.querySelector(`input[name="${name}"]:checked`).value;
        const defaults = {
            privacy: checked('settingsYouTubePrivacy'),
            playlist_id: value('settingsYouTubePlaylist') || null,
            language: value('settingsYouTubeLanguage') || null,
            made_for_kids: checked('settingsYouTubeKids') === 'true',
            category_id: value('settingsYouTubeCategory') || null,
            tags: parseTags(value('settingsYouTubeTags')),
        };
        const stateLine = document.getElementById('settingsYouTubeDefaultsState');
        try {
            await saveUploadDefaults(defaultsChannel, defaults);
            // They are the owner's now, no longer suggested from the latest video
            document.getElementById('settingsYouTubeSuggested')?.remove();
            stateLine.textContent = t('youtube.defaults.saved');
            stateLine.classList.remove('form-warning');
        } catch (error) {
            stateLine.textContent = t('youtube.defaults.save_failed', { error: error.message });
            stateLine.classList.add('form-warning');
        }
    }

    uploadBox.addEventListener('change', onUploadDefaultsChange);

    window.YouTube = {
        ready,
        get: () => status,
        reload: load,
        // Tell the app's other tabs (the page Google sends back to does it)
        announce: (message) => tabs.postMessage(message),
        sync,
        // The connect button, disabled while the app has no OAuth client
        connectLink,
        avatar,
        formatPublishDate,
        watchUrl,
        statusChip,
        sendChip,
        uploadOptions,
        optionSelect,
        parseTags,
    };
})();
