import { useRef, useEffect, useCallback } from 'react';

interface Props {
  audioUrl: string | null;
  isPlaying: boolean;
  progress: number; // 0-1
}

export function Waveform({ audioUrl, isPlaying, progress }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const waveDataRef = useRef<Float32Array | null>(null);
  const animRef = useRef<number>(0);

  // Decode audio and extract waveform data
  useEffect(() => {
    if (!audioUrl) {
      waveDataRef.current = null;
      return;
    }

    const ctx = new AudioContext();
    fetch(audioUrl)
      .then((r) => r.arrayBuffer())
      .then((buf) => ctx.decodeAudioData(buf))
      .then((decoded) => {
        const raw = decoded.getChannelData(0);
        // Downsample to ~200 bars
        const bars = 200;
        const blockSize = Math.floor(raw.length / bars);
        const data = new Float32Array(bars);
        for (let i = 0; i < bars; i++) {
          let sum = 0;
          for (let j = 0; j < blockSize; j++) {
            sum += Math.abs(raw[i * blockSize + j]);
          }
          data[i] = sum / blockSize;
        }
        // Normalize
        const max = Math.max(...data) || 1;
        for (let i = 0; i < data.length; i++) data[i] /= max;
        waveDataRef.current = data;
      })
      .catch(() => {
        waveDataRef.current = null;
      });

    return () => { ctx.close(); };
  }, [audioUrl]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const data = waveDataRef.current;

    ctx.clearRect(0, 0, w, h);

    if (!data || data.length === 0) {
      // Draw idle line
      ctx.strokeStyle = '#2e2e35';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();
      return;
    }

    const barWidth = w / data.length;
    const gap = 1;
    const midY = h / 2;
    const progressX = progress * w;

    for (let i = 0; i < data.length; i++) {
      const x = i * barWidth;
      const barH = data[i] * (h * 0.8);

      const isPast = x < progressX;
      if (isPast) {
        ctx.fillStyle = '#00e676';
        ctx.shadowColor = 'rgba(0, 230, 118, 0.3)';
        ctx.shadowBlur = 4;
      } else {
        ctx.fillStyle = '#2e2e35';
        ctx.shadowColor = 'transparent';
        ctx.shadowBlur = 0;
      }

      const bw = Math.max(barWidth - gap, 1);
      ctx.fillRect(x, midY - barH / 2, bw, barH || 1);
    }

    // Playhead
    if (progress > 0 && progress < 1) {
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#00e676';
      ctx.fillRect(progressX - 1, 0, 2, h);
    }
  }, [progress]);

  useEffect(() => {
    const loop = () => {
      draw();
      animRef.current = requestAnimationFrame(loop);
    };
    loop();
    return () => cancelAnimationFrame(animRef.current);
  }, [draw]);

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-20 rounded-md bg-surface-800 border border-border"
    />
  );
}
