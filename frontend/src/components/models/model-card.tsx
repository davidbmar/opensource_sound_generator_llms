import type { AudioModel, LoadProgress } from '../../lib/types';

interface Props {
  model: AudioModel;
  isLoading: boolean;
  loadProgress: LoadProgress | null;
  onLoad: () => void;
  onUnload: () => void;
}

const CATEGORY_COLORS: Record<string, string> = {
  sound_fx: '#ff9100',
  music: '#448aff',
  speech: '#e040fb',
};

function ProgressBar({ progress }: { progress: LoadProgress }) {
  const isDeterminate = progress.phase === 'downloading' && progress.progress < 100;

  return (
    <div className="space-y-1.5">
      {/* Progress bar track */}
      <div className="w-full h-1.5 bg-surface-600 rounded-full overflow-hidden">
        {isDeterminate ? (
          <div
            className="h-full bg-accent rounded-full transition-all duration-300 ease-out"
            style={{ width: `${Math.max(progress.progress, 2)}%` }}
          />
        ) : (
          <div
            className="h-full bg-accent/70 rounded-full"
            style={{
              width: '40%',
              animation: 'progress-pulse 1.5s ease-in-out infinite',
            }}
          />
        )}
      </div>

      {/* Phase detail text */}
      <div className="flex items-center justify-between">
        <span className="font-mono text-[10px] text-text-muted truncate">
          {progress.detail}
        </span>
        {isDeterminate && (
          <span className="font-mono text-[10px] text-accent ml-2 tabular-nums">
            {progress.progress.toFixed(0)}%
          </span>
        )}
      </div>
    </div>
  );
}

export function ModelCard({ model, isLoading, loadProgress, onLoad, onUnload }: Props) {
  const catColor = CATEGORY_COLORS[model.category] || '#888';

  return (
    <div
      className={`
        model-card animate-fade-in-up
        relative rounded-lg border overflow-hidden
        transition-all duration-200
        ${model.is_loaded
          ? 'border-accent/40 bg-accent-subtle shadow-[0_0_20px_rgba(0,230,118,0.06)]'
          : 'border-border bg-surface-800 hover:border-border-active hover:bg-surface-700'
        }
      `}
    >
      {/* Status LED */}
      <div className="absolute top-3 right-3 flex items-center gap-1.5">
        <div
          className={`w-2 h-2 rounded-full ${
            model.is_loaded
              ? 'bg-accent shadow-[0_0_6px_rgba(0,230,118,0.8)]'
              : 'bg-surface-500'
          }`}
          style={model.is_loaded ? { animation: 'vu-pulse 2s ease-in-out infinite' } : {}}
        />
      </div>

      <div className="p-4">
        {/* Category badge */}
        <div
          className="inline-block px-1.5 py-0.5 text-[10px] font-mono font-semibold tracking-widest uppercase rounded mb-2"
          style={{
            color: catColor,
            background: `${catColor}15`,
            border: `1px solid ${catColor}25`,
          }}
        >
          {model.category.replace('_', ' ')}
        </div>

        {/* Model name */}
        <h3 className="font-display font-semibold text-sm text-text-primary mb-1">
          {model.name}
        </h3>

        {/* Description */}
        <p className="text-xs text-text-secondary leading-relaxed mb-3 line-clamp-2">
          {model.description}
        </p>

        {/* Specs row */}
        <div className="flex items-center gap-3 mb-3 font-mono text-[10px] text-text-muted">
          <span>{model.size_gb} GB</span>
          <span className="text-surface-500">│</span>
          <span>{(model.sample_rate / 1000).toFixed(model.sample_rate % 1000 ? 1 : 0)}kHz</span>
          <span className="text-surface-500">│</span>
          <span>{model.library}</span>
        </div>

        {/* Progress bar (replaces button when loading) */}
        {isLoading && loadProgress ? (
          <ProgressBar progress={loadProgress} />
        ) : (
          /* Load/Unload button */
          <button
            onClick={model.is_loaded ? onUnload : onLoad}
            disabled={isLoading}
            className={`
              w-full py-2 rounded text-xs font-mono font-medium tracking-wide
              transition-all duration-150 flex items-center justify-center gap-2
              ${model.is_loaded
                ? 'bg-surface-600 text-text-secondary hover:bg-surface-500 border border-border'
                : 'bg-accent/12 text-accent border border-accent/25 hover:bg-accent/20 hover:border-accent/40'
              }
              disabled:opacity-40 disabled:cursor-not-allowed
            `}
          >
            {isLoading ? (
              <>
                <div className="spinner" />
                LOADING...
              </>
            ) : model.is_loaded ? (
              'UNLOAD'
            ) : (
              'LOAD MODEL'
            )}
          </button>
        )}
      </div>
    </div>
  );
}
