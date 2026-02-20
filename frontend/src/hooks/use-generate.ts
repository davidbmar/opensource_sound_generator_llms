import { useState, useCallback } from 'react';
import type { GenerateParams, GenerateProgress, HistoryEntry, AudioModel } from '../lib/types';
import * as api from '../lib/api-client';

let entryCounter = 0;

export interface GenerationProgress {
  step: number;
  totalSteps: number;
  percentage: number;
  phase: string;
}

export function useGenerate() {
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [currentAudioUrl, setCurrentAudioUrl] = useState<string | null>(null);
  const [progress, setProgress] = useState<GenerationProgress | null>(null);

  const generate = useCallback(async (params: GenerateParams, model: AudioModel) => {
    setGenerating(true);
    setError(null);
    setProgress(null);

    try {
      let completionData: GenerateProgress | null = null;

      await api.generateAudioStream(params, (event: GenerateProgress) => {
        switch (event.phase) {
          case 'generating':
            setProgress({
              step: event.step ?? 0,
              totalSteps: event.total_steps ?? 0,
              percentage: event.progress ?? 0,
              phase: 'generating',
            });
            break;
          case 'encoding':
            setProgress({
              step: 0,
              totalSteps: 0,
              percentage: event.progress ?? 95,
              phase: 'encoding',
            });
            break;
          case 'complete':
            completionData = event;
            break;
          case 'error':
            setError(event.detail ?? 'Generation failed');
            break;
        }
      });

      if (!completionData) {
        // If error was already set via the 'error' phase, just return
        return undefined;
      }

      const data = completionData as GenerateProgress;

      if (!data.audio_id) {
        throw new Error('No audio ID received');
      }

      // Fetch the WAV audio via separate HTTP request (avoids large SSE payloads)
      const audioRes = await fetch(`/api/audio/${data.audio_id}`);
      if (!audioRes.ok) {
        throw new Error('Failed to fetch generated audio');
      }
      const blob = await audioRes.blob();
      const audioUrl = URL.createObjectURL(blob);

      const entry: HistoryEntry = {
        id: `gen-${++entryCounter}`,
        model_id: params.model_id,
        model_name: model.name,
        category: model.category,
        prompt: params.prompt,
        audioUrl,
        duration: data.duration ?? 0,
        generationTime: data.generation_time ?? 0,
        sampleRate: data.sample_rate ?? 16000,
        timestamp: new Date(),
      };

      setCurrentAudioUrl(audioUrl);
      setHistory((prev) => [entry, ...prev]);

      return entry;
    } catch (e) {
      const message = e instanceof Error ? e.message : 'Generation failed';
      setError(message);
      throw e;
    } finally {
      setGenerating(false);
      setProgress(null);
    }
  }, []);

  const playFromHistory = useCallback((entry: HistoryEntry) => {
    setCurrentAudioUrl(entry.audioUrl);
  }, []);

  const clearHistory = useCallback(() => {
    history.forEach((entry) => URL.revokeObjectURL(entry.audioUrl));
    setHistory([]);
    setCurrentAudioUrl(null);
  }, [history]);

  return {
    generating,
    error,
    progress,
    history,
    currentAudioUrl,
    generate,
    playFromHistory,
    clearHistory,
    clearError: () => setError(null),
  };
}
