import { useState, useEffect, useCallback } from 'react';
import type { AudioModel, Category, LoadProgress } from '../lib/types';
import * as api from '../lib/api-client';

export function useModels() {
  const [models, setModels] = useState<AudioModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [loadingModelId, setLoadingModelId] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<LoadProgress | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<Category | null>(null);

  const fetchModels = useCallback(async () => {
    try {
      const data = await api.getModels();
      setModels(data);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch models');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  const loadModel = useCallback(async (modelId: string) => {
    setLoadingModelId(modelId);
    setLoadProgress(null);
    try {
      await api.loadModelStream(modelId, (progress) => {
        setLoadProgress(progress);
        if (progress.phase === 'error') {
          setError(progress.detail);
        }
      });
      // Refresh model list to update is_loaded flags
      await fetchModels();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load model');
      throw e;
    } finally {
      setLoadingModelId(null);
      setLoadProgress(null);
    }
  }, [fetchModels]);

  const unloadModel = useCallback(async (modelId: string) => {
    try {
      await api.unloadModel(modelId);
      await fetchModels();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to unload model');
    }
  }, [fetchModels]);

  const filteredModels = categoryFilter
    ? models.filter((m) => m.category === categoryFilter)
    : models;

  const activeModel = models.find((m) => m.is_loaded) || null;

  return {
    models: filteredModels,
    allModels: models,
    activeModel,
    loading,
    error,
    loadingModelId,
    loadProgress,
    loadModel,
    unloadModel,
    categoryFilter,
    setCategoryFilter,
    clearError: () => setError(null),
  };
}
