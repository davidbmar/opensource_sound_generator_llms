import { useState, useEffect, useRef } from 'react';
import type { AudioModel } from '../../lib/types';
import type { GenerationProgress } from '../../hooks/use-generate';

const PLACEHOLDERS: Record<string, string> = {
  sound_fx: 'A dog barking in a park with birds chirping...',
  music: 'Upbeat jazz piano with a walking bass line...',
  speech: 'Hello, welcome to the audio generation demo!',
};

interface Props {
  activeModel: AudioModel | null;
  generating: boolean;
  progress: GenerationProgress | null;
  onGenerate: (prompt: string) => void;
}

export function PromptInput({ activeModel, generating, progress, onGenerate }: Props) {
  const [prompt, setPrompt] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const startRef = useRef<number>(0);

  useEffect(() => {
    if (generating) {
      startRef.current = Date.now();
      setElapsed(0);
      const timer = setInterval(() => {
        setElapsed(Math.floor((Date.now() - startRef.current) / 1000));
      }, 1000);
      return () => clearInterval(timer);
    } else {
      setElapsed(0);
    }
  }, [generating]);

  const placeholder = activeModel
    ? PLACEHOLDERS[activeModel.category] || 'Describe the audio you want...'
    : 'Load a model to begin generating';

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (prompt.trim() && activeModel && !generating) {
      onGenerate(prompt.trim());
    }
  };

  const progressLabel = progress
    ? progress.phase === 'encoding'
      ? 'Encoding audio...'
      : progress.totalSteps > 0
        ? `Step ${progress.step}/${progress.totalSteps}`
        : `${Math.round(progress.percentage)}%`
    : '';

  return (
    <form onSubmit={handleSubmit} className="relative">
      <textarea
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder={placeholder}
        disabled={!activeModel || generating}
        rows={3}
        className="
          w-full px-4 py-3 rounded-lg resize-none
          bg-surface-800 border border-border
          text-sm text-text-primary placeholder:text-text-muted
          focus:outline-none focus:border-accent/40 focus:shadow-[0_0_0_1px_rgba(0,230,118,0.15)]
          disabled:opacity-40 disabled:cursor-not-allowed
          transition-all duration-150
        "
        onKeyDown={(e) => {
          if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
            handleSubmit(e);
          }
        }}
      />

      {generating && (
        <div className="mt-2 space-y-1">
          {progress && (
            <div className="w-full h-1.5 bg-surface-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-accent rounded-full transition-all duration-300 ease-out animate-pulse"
                style={{ width: `${Math.min(progress.percentage, 100)}%` }}
              />
            </div>
          )}
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-mono text-accent">
              {progress ? progressLabel : 'Starting...'}
            </span>
            <span className="text-[10px] font-mono text-text-muted">
              {elapsed}s{progress ? ` · ${Math.round(progress.percentage)}%` : ''}
            </span>
          </div>
        </div>
      )}

      <div className="flex items-center justify-between mt-2">
        <span className="text-[10px] font-mono text-text-muted">
          {activeModel ? `Cmd+Enter to generate` : 'No model loaded'}
        </span>
        <button
          type="submit"
          disabled={!prompt.trim() || !activeModel || generating}
          className="
            px-5 py-2 rounded-md text-xs font-mono font-semibold tracking-wider
            bg-accent text-surface-900
            hover:shadow-[0_0_20px_rgba(0,230,118,0.3)]
            disabled:opacity-30 disabled:cursor-not-allowed disabled:shadow-none
            transition-all duration-150
            flex items-center gap-2
          "
        >
          {generating ? (
            <>
              <div className="spinner !w-3.5 !h-3.5 !border-surface-900/30 !border-t-surface-900" />
              GENERATING
            </>
          ) : (
            'GENERATE'
          )}
        </button>
      </div>
    </form>
  );
}
