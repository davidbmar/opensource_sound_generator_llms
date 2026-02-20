import type { AudioModel, Category, LoadProgress } from '../../lib/types';
import { ModelCard } from './model-card';
import { CategoryFilter } from './category-filter';

interface Props {
  models: AudioModel[];
  loadingModelId: string | null;
  loadProgress: LoadProgress | null;
  categoryFilter: Category | null;
  onCategoryChange: (cat: Category | null) => void;
  onLoad: (modelId: string) => void;
  onUnload: (modelId: string) => void;
}

export function ModelGrid({
  models,
  loadingModelId,
  loadProgress,
  categoryFilter,
  onCategoryChange,
  onLoad,
  onUnload,
}: Props) {
  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <div className="w-1 h-4 bg-accent rounded-full" />
          <h2 className="font-mono text-xs font-semibold tracking-widest text-text-secondary uppercase">
            Models
          </h2>
          <span className="font-mono text-[10px] text-text-muted">
            ({models.length})
          </span>
        </div>
        <CategoryFilter active={categoryFilter} onChange={onCategoryChange} />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {models.map((model) => (
          <ModelCard
            key={model.id}
            model={model}
            isLoading={loadingModelId === model.id}
            loadProgress={loadingModelId === model.id ? loadProgress : null}
            onLoad={() => onLoad(model.id)}
            onUnload={() => onUnload(model.id)}
          />
        ))}
      </div>

      {models.length === 0 && (
        <div className="text-center py-12 text-text-muted font-mono text-sm">
          No models in this category
        </div>
      )}
    </div>
  );
}
