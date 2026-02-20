import type { HistoryEntry } from '../../lib/types';

const CATEGORY_COLORS: Record<string, string> = {
  sound_fx: '#ff9100',
  music: '#448aff',
  speech: '#e040fb',
};

interface Props {
  entries: HistoryEntry[];
  onPlay: (entry: HistoryEntry) => void;
  onClear: () => void;
}

export function HistoryPanel({ entries, onPlay, onClear }: Props) {
  return (
    <div>
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className="w-1 h-3 bg-accent/50 rounded-full" />
          <h3 className="font-mono text-[10px] font-semibold tracking-widest text-text-muted uppercase">
            Compare
          </h3>
          {entries.length > 0 && (
            <span className="font-mono text-[10px] text-text-muted">
              ({entries.length})
            </span>
          )}
        </div>
        {entries.length > 0 && (
          <button
            onClick={onClear}
            className="text-[10px] font-mono text-text-muted hover:text-danger transition-colors"
          >
            Clear
          </button>
        )}
      </div>

      {entries.length === 0 ? (
        <div className="py-8 text-center text-text-muted font-mono text-xs">
          Generate audio to compare timing across models
        </div>
      ) : (
        <div className="space-y-3">
          {/* Timing compare table */}
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[10px]">
              <thead>
                <tr className="text-text-muted border-b border-border">
                  <th className="pb-1.5 pr-2 font-semibold tracking-widest uppercase">Model</th>
                  <th className="pb-1.5 pr-2 font-semibold tracking-widest uppercase text-right">Gen</th>
                  <th className="pb-1.5 pr-2 font-semibold tracking-widest uppercase text-right">Dur</th>
                  <th className="pb-1.5 font-semibold tracking-widest uppercase text-right">RTF</th>
                </tr>
              </thead>
              <tbody>
                {entries.map((entry) => {
                  const rtf = entry.duration > 0
                    ? entry.duration / entry.generationTime
                    : 0;
                  return (
                    <tr
                      key={entry.id}
                      className="border-b border-border/30 hover:bg-surface-700/50 cursor-pointer transition-colors"
                      onClick={() => onPlay(entry)}
                    >
                      <td className="py-1.5 pr-2">
                        <span
                          className="text-[9px] font-semibold tracking-wider uppercase"
                          style={{ color: CATEGORY_COLORS[entry.category] }}
                        >
                          {entry.model_name}
                        </span>
                      </td>
                      <td className="py-1.5 pr-2 text-right text-text-secondary tabular-nums">
                        {entry.generationTime.toFixed(1)}s
                      </td>
                      <td className="py-1.5 pr-2 text-right text-text-secondary tabular-nums">
                        {entry.duration.toFixed(1)}s
                      </td>
                      <td className="py-1.5 text-right tabular-nums">
                        <span className={rtf >= 1 ? 'text-accent' : 'text-warn'}>
                          {rtf.toFixed(1)}x
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Detailed history cards */}
          <div className="space-y-2 max-h-[300px] overflow-y-auto pr-1">
            {entries.map((entry) => (
              <button
                key={entry.id}
                onClick={() => onPlay(entry)}
                className="
                  w-full text-left p-3 rounded-lg
                  bg-surface-800 border border-border
                  hover:border-border-active hover:bg-surface-700
                  transition-all duration-150
                  group
                "
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <span
                        className="text-[9px] font-mono font-semibold tracking-widest uppercase px-1 py-0.5 rounded"
                        style={{
                          color: CATEGORY_COLORS[entry.category],
                          background: `${CATEGORY_COLORS[entry.category]}15`,
                        }}
                      >
                        {entry.model_name}
                      </span>
                      <span className="text-[9px] font-mono text-text-muted">
                        {entry.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                    <p className="text-xs text-text-primary truncate">
                      {entry.prompt}
                    </p>
                    <div className="flex items-center gap-3 mt-1">
                      <span className="text-[9px] font-mono text-text-muted tabular-nums">
                        {(entry.sampleRate / 1000).toFixed(entry.sampleRate % 1000 ? 1 : 0)}kHz
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-col items-end gap-1 shrink-0">
                    <span className="font-mono text-[10px] text-text-muted tabular-nums">
                      {entry.duration.toFixed(1)}s audio
                    </span>
                    <span className="font-mono text-[10px] text-accent tabular-nums">
                      {entry.generationTime.toFixed(1)}s gen
                    </span>
                  </div>

                  <div className="
                    w-7 h-7 rounded-full flex items-center justify-center
                    bg-surface-600 text-text-muted text-xs
                    group-hover:bg-accent group-hover:text-surface-900
                    transition-all duration-150
                    shrink-0
                  ">
                    ▶
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
