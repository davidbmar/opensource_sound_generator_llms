import type { Category } from '../../lib/types';

const CATEGORIES: { value: Category | null; label: string; icon: string }[] = [
  { value: null, label: 'ALL', icon: '◈' },
  { value: 'sound_fx', label: 'SFX', icon: '◉' },
  { value: 'music', label: 'MUSIC', icon: '♬' },
  { value: 'speech', label: 'SPEECH', icon: '◎' },
];

interface Props {
  active: Category | null;
  onChange: (cat: Category | null) => void;
}

export function CategoryFilter({ active, onChange }: Props) {
  return (
    <div className="flex gap-1">
      {CATEGORIES.map(({ value, label, icon }) => {
        const isActive = active === value;
        return (
          <button
            key={label}
            onClick={() => onChange(value)}
            className={`
              px-3 py-1.5 text-xs font-mono font-medium tracking-wider
              rounded transition-all duration-150
              ${isActive
                ? 'bg-accent/15 text-accent border border-accent/30'
                : 'bg-surface-700 text-text-secondary border border-transparent hover:text-text-primary hover:bg-surface-600'
              }
            `}
          >
            <span className="mr-1.5">{icon}</span>
            {label}
          </button>
        );
      })}
    </div>
  );
}
