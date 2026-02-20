import { useRef, useState, useEffect } from 'react';
import { Waveform } from './waveform';

interface Props {
  audioUrl: string | null;
}

export function AudioPlayer({ audioUrl }: Props) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    setIsPlaying(false);
    setProgress(0);
    setDuration(0);
    if (audioRef.current) {
      audioRef.current.load();
    }
  }, [audioUrl]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;

    const onTime = () => {
      if (audio.duration) {
        setProgress(audio.currentTime / audio.duration);
      }
    };
    const onMeta = () => setDuration(audio.duration);
    const onEnd = () => { setIsPlaying(false); setProgress(0); };
    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);

    audio.addEventListener('timeupdate', onTime);
    audio.addEventListener('loadedmetadata', onMeta);
    audio.addEventListener('ended', onEnd);
    audio.addEventListener('play', onPlay);
    audio.addEventListener('pause', onPause);

    return () => {
      audio.removeEventListener('timeupdate', onTime);
      audio.removeEventListener('loadedmetadata', onMeta);
      audio.removeEventListener('ended', onEnd);
      audio.removeEventListener('play', onPlay);
      audio.removeEventListener('pause', onPause);
    };
  }, [audioUrl]);

  const togglePlay = () => {
    if (!audioRef.current || !audioUrl) return;
    if (isPlaying) {
      audioRef.current.pause();
    } else {
      audioRef.current.play();
    }
  };

  const formatTime = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${sec.toString().padStart(2, '0')}`;
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2 mb-1">
        <div className="w-1 h-3 bg-accent/50 rounded-full" />
        <h3 className="font-mono text-[10px] font-semibold tracking-widest text-text-muted uppercase">
          Output
        </h3>
      </div>

      <Waveform audioUrl={audioUrl} isPlaying={isPlaying} progress={progress} />

      <div className="flex items-center gap-3">
        <button
          onClick={togglePlay}
          disabled={!audioUrl}
          className="
            w-9 h-9 rounded-full flex items-center justify-center
            bg-accent text-surface-900 text-lg
            hover:shadow-[0_0_16px_rgba(0,230,118,0.4)]
            disabled:opacity-20 disabled:cursor-not-allowed
            transition-all duration-150
          "
        >
          {isPlaying ? '||' : '>'}
        </button>

        <div className="flex-1 font-mono text-[11px] text-text-secondary tabular-nums">
          {audioUrl ? (
            <>
              {formatTime(progress * duration)} / {formatTime(duration)}
            </>
          ) : (
            <span className="text-text-muted">No audio generated yet</span>
          )}
        </div>

        {audioUrl && (
          <a
            href={audioUrl}
            download="generated-audio.wav"
            className="
              px-3 py-1 rounded text-[10px] font-mono
              bg-surface-700 text-text-secondary border border-border
              hover:text-text-primary hover:bg-surface-600
              transition-all duration-150
            "
          >
            WAV download
          </a>
        )}
      </div>

      <audio ref={audioRef} src={audioUrl || undefined} preload="auto" />
    </div>
  );
}
