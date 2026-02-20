import { useState } from 'react';
import { useModels } from './hooks/use-models';
import { useGenerate } from './hooks/use-generate';
import { useSystemInfo } from './hooks/use-system-info';
import { ModelGrid } from './components/models/model-grid';
import { PromptInput } from './components/generate/prompt-input';
import { ParamPanel } from './components/generate/param-panel';
import { AudioPlayer } from './components/audio/audio-player';
import { HistoryPanel } from './components/history/history-panel';
import type { GenerateParams } from './lib/types';

function App() {
  const {
    models,
    activeModel,
    loading: modelsLoading,
    error: modelsError,
    loadingModelId,
    loadProgress,
    loadModel,
    unloadModel,
    categoryFilter,
    setCategoryFilter,
    clearError: clearModelsError,
  } = useModels();

  const {
    generating,
    error: genError,
    progress: genProgress,
    history,
    currentAudioUrl,
    generate,
    playFromHistory,
    clearHistory,
    clearError: clearGenError,
  } = useGenerate();

  const { info: systemInfo } = useSystemInfo();

  const [params, setParams] = useState({
    duration: 5,
    guidance_scale: 3.5,
    num_inference_steps: 20,
    negative_prompt: '',
    speaker: '',
    voice_description: '',
  });

  const handleGenerate = async (prompt: string) => {
    if (!activeModel) return;

    const genParams: GenerateParams = {
      model_id: activeModel.id,
      prompt,
      duration: params.duration,
      guidance_scale: params.guidance_scale,
      num_inference_steps: params.num_inference_steps,
    };

    if (params.negative_prompt) genParams.negative_prompt = params.negative_prompt;
    if (params.speaker) genParams.speaker = params.speaker;
    if (params.voice_description) genParams.voice_description = params.voice_description;

    await generate(genParams, activeModel);
  };

  const error = modelsError || genError;

  return (
    <div className="min-h-screen bg-surface-900">
      {/* Header */}
      <header className="border-b border-border bg-surface-800/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5">
              <div className="w-2.5 h-2.5 rounded-full bg-accent shadow-[0_0_8px_rgba(0,230,118,0.5)]" />
              <div className="w-2.5 h-2.5 rounded-full bg-warn/70" />
              <div className="w-2.5 h-2.5 rounded-full bg-surface-500" />
            </div>
            <h1 className="font-mono text-sm font-semibold tracking-wide text-text-primary">
              SOUND<span className="text-accent">GEN</span>
            </h1>
            <span className="font-mono text-[10px] text-text-muted tracking-wider">
              OPEN SOURCE AUDIO MODELS
            </span>
          </div>

          {/* System info badge */}
          {systemInfo && (
            <div className="flex items-center gap-3 font-mono text-[10px] text-text-muted">
              <span className="flex items-center gap-1">
                <span className={`w-1.5 h-1.5 rounded-full ${
                  systemInfo.device.type === 'mps' ? 'bg-accent' :
                  systemInfo.device.type === 'cuda' ? 'bg-accent' : 'bg-warn'
                }`} />
                {systemInfo.device.type.toUpperCase()}
              </span>
              {systemInfo.memory.total_gb && (
                <span>{systemInfo.memory.available_gb?.toFixed(0)}GB free</span>
              )}
              <span>PyTorch {systemInfo.torch_version}</span>
            </div>
          )}
        </div>
      </header>

      {/* Error banner */}
      {error && (
        <div className="max-w-7xl mx-auto px-4 mt-3">
          <div className="bg-danger/10 border border-danger/30 rounded-lg px-4 py-2 flex items-center justify-between">
            <span className="font-mono text-xs text-danger">{error}</span>
            <button
              onClick={() => { clearModelsError(); clearGenError(); }}
              className="text-danger/50 hover:text-danger text-sm ml-3"
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {/* Active model indicator */}
      {activeModel && (
        <div className="max-w-7xl mx-auto px-4 mt-3">
          <div className="bg-accent-subtle border border-accent/20 rounded-lg px-4 py-2 flex items-center gap-3">
            <div className="w-2 h-2 rounded-full bg-accent shadow-[0_0_6px_rgba(0,230,118,0.8)]"
              style={{ animation: 'vu-pulse 2s ease-in-out infinite' }}
            />
            <span className="font-mono text-xs text-accent">
              {activeModel.name}
            </span>
            <span className="font-mono text-[10px] text-text-muted">
              {activeModel.size_gb}GB · {(activeModel.sample_rate / 1000).toFixed(
                activeModel.sample_rate % 1000 ? 1 : 0
              )}kHz · {activeModel.library}
            </span>
          </div>
        </div>
      )}

      {/* Main content */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_340px] gap-6">
          {/* Left column: models + generate */}
          <div className="space-y-6">
            {/* Model grid */}
            {modelsLoading ? (
              <div className="flex items-center justify-center py-16">
                <div className="spinner" />
                <span className="ml-3 font-mono text-xs text-text-muted">Loading models...</span>
              </div>
            ) : (
              <ModelGrid
                models={models}
                loadingModelId={loadingModelId}
                loadProgress={loadProgress}
                categoryFilter={categoryFilter}
                onCategoryChange={setCategoryFilter}
                onLoad={loadModel}
                onUnload={unloadModel}
              />
            )}

            {/* Generate section */}
            <div className="border-t border-border pt-6 space-y-4">
              <PromptInput
                activeModel={activeModel}
                generating={generating}
                progress={genProgress}
                onGenerate={handleGenerate}
              />
              <AudioPlayer audioUrl={currentAudioUrl} />
            </div>
          </div>

          {/* Right column: params + history */}
          <div className="space-y-6">
            <div className="bg-surface-800 border border-border rounded-lg p-4">
              <ParamPanel
                activeModel={activeModel}
                params={params}
                onChange={setParams}
              />
            </div>

            <div className="bg-surface-800 border border-border rounded-lg p-4">
              <HistoryPanel
                entries={history}
                onPlay={playFromHistory}
                onClear={clearHistory}
              />
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
