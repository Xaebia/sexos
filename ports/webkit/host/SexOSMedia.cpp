// SPDX-License-Identifier: GPL-3.0-only
// <video> and <audio> for the SexOS port. The engine decodes nothing: the host does
// (sex-media in Prism: FFmpeg inside the program, sound to the program's sound ring) and
// this player asks it how far it is, sixty times a second while a stream is open, and
// tells WebCore what changed. A picture is asked for when the page paints.

#include "config.h"
#include "sexos_web.h"
#include <stdio.h>

#if ENABLE(VIDEO)

#include <WebCore/GraphicsContext.h>
#include <WebCore/MediaPlayer.h>
#include <WebCore/MediaPlayerPrivate.h>
#include <WebCore/NativeImage.h>
#include <WebCore/NotImplemented.h>
#include <WebCore/PlatformTimeRanges.h>
#include <WebCore/RefPtrCairo.h>
#include <cairo.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/RunLoop.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/ThreadSafeWeakPtr.h>
#include <wtf/text/CString.h>

using namespace WebCore;

namespace {

sexos_web_media_host s_host;
bool s_haveHost;

class MediaPlayerPrivateSexOS final
    : public MediaPlayerPrivateInterface
    , public CanMakeWeakPtr<MediaPlayerPrivateSexOS>
    , public RefCounted<MediaPlayerPrivateSexOS> {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MediaPlayerPrivateSexOS);
public:
    void ref() const final { RefCounted::ref(); }
    void deref() const final { RefCounted::deref(); }

    explicit MediaPlayerPrivateSexOS(MediaPlayer& player)
        : m_player(player)
        , m_poll(RunLoop::mainSingleton(), "MediaPlayerPrivateSexOS::poll"_s, this, &MediaPlayerPrivateSexOS::poll)
    {
    }

    ~MediaPlayerPrivateSexOS() { close(); }

    constexpr MediaPlayerType mediaPlayerType() const final { return MediaPlayerType::SexOS; }

    void load(const String& url) final
    {
        close();
        RefPtr player = m_player.get();
        if (!s_haveHost || !s_host.open || !player) {
            fail(MediaPlayer::NetworkState::FormatError);
            return;
        }
        m_stream = s_host.open(s_host.context, url.utf8().data(), player->referrer().utf8().data());
        if (!m_stream) {
            fail(MediaPlayer::NetworkState::FormatError);
            return;
        }
        m_networkState = MediaPlayer::NetworkState::Loading;
        player->networkStateChanged();
        apply();
        m_poll.startRepeating(16_ms);
    }
#if ENABLE(MEDIA_SOURCE)
    void load(const URL&, const LoadOptions&, MediaSourcePrivateClient&) final { fail(MediaPlayer::NetworkState::FormatError); }
#endif
#if ENABLE(MEDIA_STREAM)
    void load(MediaStreamPrivate&) final { fail(MediaPlayer::NetworkState::FormatError); }
#endif
    void cancelLoad() final { close(); }

    void play() final
    {
        m_paused = false;
        if (m_stream && s_host.play)
            s_host.play(s_host.context, m_stream, 1);
    }
    void pause() final
    {
        m_paused = true;
        if (m_stream && s_host.play)
            s_host.play(s_host.context, m_stream, 0);
    }
    bool paused() const final { return m_paused; }

    FloatSize naturalSize() const final { return FloatSize(m_state.width, m_state.height); }
    bool hasVideo() const final { return m_state.has_video; }
    bool hasAudio() const final { return m_state.has_audio; }
    void setPageIsVisible(bool) final { }

    MediaTime duration() const final
    {
        if (m_state.duration < 0)
            return MediaTime::positiveInfiniteTime();
        return m_state.ready ? MediaTime::createWithDouble(m_state.duration) : MediaTime::invalidTime();
    }
    MediaTime currentTime() const final { return MediaTime::createWithDouble(m_seeking ? m_seekTo : m_state.time); }
    MediaTime maxTimeSeekable() const final { return m_state.duration > 0 ? MediaTime::createWithDouble(m_state.duration) : MediaTime::zeroTime(); }

    Ref<MediaTimePromise> seekToTarget(const SeekTarget& target) final
    {
        m_seeking = true;
        m_seekTo = target.time.toDouble();
        m_seekFrame = m_state.frame;
        m_seekAsked = MonotonicTime::now();
        if (m_stream && s_host.seek)
            s_host.seek(s_host.context, m_stream, m_seekTo);
        return MediaTimePromise::createAndResolve(target.time);
    }

    void setRateDouble(double rate) final
    {
        m_rate = rate;
        if (m_stream && s_host.rate)
            s_host.rate(s_host.context, m_stream, rate);
    }
    void setVolume(float volume) final { m_volume = volume; applyVolume(); }
    void setMuted(bool muted) final { m_muted = muted; applyVolume(); }

    MediaPlayer::NetworkState networkState() const final { return m_networkState; }
    MediaPlayer::ReadyState readyState() const final { return m_readyState; }
    const PlatformTimeRanges& buffered() const final { return m_buffered; }
    bool didLoadingProgress() const final { return std::exchange(m_progressed, false); }

    void paint(GraphicsContext& context, const FloatRect& rect) final
    {
        if (!m_stream || !s_host.frame || m_state.width <= 0 || m_state.height <= 0 || context.paintingDisabled())
            return;
        int width = m_state.width;
        int height = m_state.height;
        if (!m_surface || cairo_image_surface_get_width(m_surface.get()) != width || cairo_image_surface_get_height(m_surface.get()) != height) {
            m_surface = adoptRef(cairo_image_surface_create(CAIRO_FORMAT_RGB24, width, height));
            m_painted = ~0ull;
        }
        if (cairo_surface_status(m_surface.get()) != CAIRO_STATUS_SUCCESS)
            return;
        if (m_painted != m_state.frame) {
            cairo_surface_flush(m_surface.get());
            if (!s_host.frame(s_host.context, m_stream, cairo_image_surface_get_data(m_surface.get()), width, height, cairo_image_surface_get_stride(m_surface.get())))
                return;
            cairo_surface_mark_dirty(m_surface.get());
            m_painted = m_state.frame;
        }
        // A new image each time: the surface's pixels change under one that was kept.
        if (RefPtr image = NativeImage::createTransient(RefPtr { m_surface }))
            context.drawNativeImage(*image, rect, FloatRect(0, 0, width, height));
    }

    DestinationColorSpace colorSpace() final { return DestinationColorSpace::SRGB(); }

private:
    void applyVolume()
    {
        if (m_stream && s_host.volume)
            s_host.volume(s_host.context, m_stream, m_volume, m_muted);
    }

    // What the page set before the stream was open.
    void apply()
    {
        applyVolume();
        if (m_rate != 1 && s_host.rate)
            s_host.rate(s_host.context, m_stream, m_rate);
        if (!m_paused && s_host.play)
            s_host.play(s_host.context, m_stream, 1);
    }

    void close()
    {
        m_poll.stop();
        if (m_stream && s_haveHost && s_host.close)
            s_host.close(s_host.context, m_stream);
        m_stream = 0;
        m_state = { };
        m_seeking = false;
    }

    void fail(MediaPlayer::NetworkState state)
    {
        close();
        m_networkState = state;
        m_readyState = MediaPlayer::ReadyState::HaveNothing;
        if (RefPtr player = m_player.get())
            player->networkStateChanged();
    }

    void poll()
    {
        RefPtr player = m_player.get();
        if (!m_stream || !player || !s_host.state)
            return;
        Ref protectedThis { *this };
        auto was = m_state;
        sexos_web_media_state now { };
        s_host.state(s_host.context, m_stream, &now);
        m_state = now;
        // The first minutes of a stream leave a trace a second: what the host said last.
        if (!(++m_polls % 64) && m_polls < 64 * 120)
            { printf("[web.media] poll=%u time=%.2f ready=%d ended=%d frame=%llu paused=%d\n", m_polls, now.time, now.ready, now.ended, static_cast<unsigned long long>(now.frame), m_paused); fflush(stdout); }
        if (now.failed) {
            fail(now.failed == 2 ? MediaPlayer::NetworkState::NetworkError : (was.ready ? MediaPlayer::NetworkState::DecodeError : MediaPlayer::NetworkState::FormatError));
            return;
        }
        if (now.buffered != was.buffered) {
            m_progressed = true;
            m_buffered = PlatformTimeRanges(MediaTime::zeroTime(), MediaTime::createWithDouble(now.buffered));
        }
        if (now.width != was.width || now.height != was.height)
            player->sizeChanged();
        if (now.duration != was.duration)
            player->durationChanged();
        if (now.has_video != was.has_video || now.has_audio != was.has_audio)
            player->characteristicChanged();
        auto ready = now.ready >= 3 ? MediaPlayer::ReadyState::HaveEnoughData : now.ready == 2 ? MediaPlayer::ReadyState::HaveCurrentData : now.ready == 1 ? MediaPlayer::ReadyState::HaveMetadata : MediaPlayer::ReadyState::HaveNothing;
        if (ready != m_readyState) {
            m_readyState = ready;
            player->readyStateChanged();
        }
        if (now.ready >= 3 && now.duration > 0 && now.buffered >= now.duration && m_networkState == MediaPlayer::NetworkState::Loading) {
            m_networkState = MediaPlayer::NetworkState::Loaded;
            player->networkStateChanged();
        }
        // A seek is over when the host shows a picture from after it, or (sound only, or
        // a paused stream that gives none) after a moment.
        if (m_seeking && (now.frame != m_seekFrame || MonotonicTime::now() - m_seekAsked > 400_ms)) {
            m_seeking = false;
            player->timeChanged();
        }
        if (now.ended && !was.ended)
            player->timeChanged();
        if (now.frame != was.frame) {
            if (!was.frame)
                player->firstVideoFrameAvailable();
            player->repaint();
        }
    }

    ThreadSafeWeakPtr<MediaPlayer> m_player;
    RunLoop::Timer m_poll;
    unsigned m_polls { 0 };
    uint64_t m_stream { 0 };
    sexos_web_media_state m_state { };
    MediaPlayer::NetworkState m_networkState { MediaPlayer::NetworkState::Empty };
    MediaPlayer::ReadyState m_readyState { MediaPlayer::ReadyState::HaveNothing };
    PlatformTimeRanges m_buffered;
    mutable bool m_progressed { false };
    bool m_paused { true };
    bool m_muted { false };
    float m_volume { 1 };
    double m_rate { 1 };
    bool m_seeking { false };
    double m_seekTo { 0 };
    uint64_t m_seekFrame { 0 };
    MonotonicTime m_seekAsked;
    RefPtr<cairo_surface_t> m_surface;
    uint64_t m_painted { ~0ull };
};

// What the host's decoders play (sex-media's list). Codec strings are not weighed yet:
// a stream whose codec the host lacks fails when it is opened.
const ASCIILiteral s_types[] = {
    "video/mp4"_s, "video/webm"_s, "video/ogg"_s, "video/quicktime"_s, "video/x-matroska"_s,
    "audio/mp4"_s, "audio/mpeg"_s, "audio/mp3"_s, "audio/aac"_s, "audio/webm"_s, "audio/ogg"_s,
    "audio/flac"_s, "audio/wav"_s, "audio/x-wav"_s, "audio/wave"_s, "audio/x-m4a"_s,
};

class MediaPlayerFactorySexOS final : public MediaPlayerFactory {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MediaPlayerFactorySexOS);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MediaPlayerFactorySexOS);
private:
    MediaPlayerEnums::MediaEngineIdentifier identifier() const final { return MediaPlayerEnums::MediaEngineIdentifier::SexOS; }
    Ref<MediaPlayerPrivateInterface> createMediaEnginePlayer(MediaPlayer& player) const final { return adoptRef(*new MediaPlayerPrivateSexOS(player)); }
    void getSupportedTypes(HashSet<String>& types) const final
    {
        for (auto type : s_types)
            types.add(type);
    }
    MediaPlayer::SupportsType supportsTypeAndCodecs(const MediaEngineSupportParameters& parameters) const final
    {
        if (parameters.platformType != PlatformMediaDecodingType::FileOrHLS)
            return MediaPlayer::SupportsType::IsNotSupported;
        auto container = parameters.type.containerType();
        // No type given: the address decides, and the host says so when it opens it.
        if (container.isEmpty())
            return MediaPlayer::SupportsType::MayBeSupported;
        for (auto type : s_types) {
            if (equalIgnoringASCIICase(container, type))
                return parameters.type.codecs().isEmpty() ? MediaPlayer::SupportsType::MayBeSupported : MediaPlayer::SupportsType::IsSupported;
        }
        return MediaPlayer::SupportsType::IsNotSupported;
    }
};

void registerEngine(MediaEngineRegistrar registrar)
{
    registrar(makeUnique<MediaPlayerFactorySexOS>());
}

}

void sexos_web_set_media(const sexos_web_media_host* host)
{
    static bool registered;
    s_haveHost = host;
    s_host = host ? *host : sexos_web_media_host { };
    if (host && !registered) {
        registered = true;
        MediaPlayerFactorySupport::callRegisterMediaEngine(registerEngine);
    }
}

#else

void sexos_web_set_media(const sexos_web_media_host*)
{
}

#endif
