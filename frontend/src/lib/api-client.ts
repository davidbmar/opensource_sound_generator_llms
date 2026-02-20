import type { AudioModel, ModelStatus, GenerateParams, SystemInfo, LoadProgress, GenerateProgress } from './types';

const BASE = '/api';

async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function getModels(category?: string): Promise<AudioModel[]> {
  const query = category ? `?category=${category}` : '';
  return fetchJSON<AudioModel[]>(`/models${query}`);
}

export async function getModelStatus(modelId: string): Promise<ModelStatus> {
  return fetchJSON<ModelStatus>(`/models/${modelId}/status`);
}

export async function loadModel(modelId: string): Promise<ModelStatus> {
  return fetchJSON<ModelStatus>(`/models/${modelId}/load`, { method: 'POST' });
}

export async function loadModelStream(
  modelId: string,
  onProgress: (progress: LoadProgress) => void,
): Promise<void> {
  const res = await fetch(`${BASE}/models/${modelId}/load-stream`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error('No response body');

  const decoder = new TextDecoder();
  let buffer = '';

  const parseLines = (text: string) => {
    for (const line of text.split('\n')) {
      const trimmed = line.trim();
      if (trimmed.startsWith('data: ')) {
        try {
          const data = JSON.parse(trimmed.slice(6)) as LoadProgress;
          onProgress(data);
        } catch {
          // Skip malformed lines
        }
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    parseLines(lines.join('\n'));
  }

  // Flush remaining buffer and decoder
  buffer += decoder.decode();
  if (buffer.trim()) {
    parseLines(buffer);
  }
}

export async function unloadModel(modelId: string): Promise<ModelStatus> {
  return fetchJSON<ModelStatus>(`/models/${modelId}/unload`, { method: 'POST' });
}

export async function generateAudio(params: GenerateParams): Promise<{
  blob: Blob;
  generationTime: number;
  duration: number;
  sampleRate: number;
}> {
  const res = await fetch(`${BASE}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }

  const blob = await res.blob();
  return {
    blob,
    generationTime: parseFloat(res.headers.get('X-Generation-Time') || '0'),
    duration: parseFloat(res.headers.get('X-Audio-Duration') || '0'),
    sampleRate: parseInt(res.headers.get('X-Sample-Rate') || '16000'),
  };
}

export async function generateAudioStream(
  params: GenerateParams,
  onProgress: (progress: GenerateProgress) => void,
): Promise<void> {
  const res = await fetch(`${BASE}/generate-stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error('No response body');

  const decoder = new TextDecoder();
  let buffer = '';

  const parseLines = (text: string) => {
    for (const line of text.split('\n')) {
      const trimmed = line.trim();
      if (trimmed.startsWith('data: ')) {
        try {
          const data = JSON.parse(trimmed.slice(6)) as GenerateProgress;
          onProgress(data);
        } catch {
          // Skip malformed lines
        }
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    parseLines(lines.join('\n'));
  }

  // Flush remaining buffer and decoder
  buffer += decoder.decode();
  if (buffer.trim()) {
    parseLines(buffer);
  }
}

export async function getSystemInfo(): Promise<SystemInfo> {
  return fetchJSON<SystemInfo>('/system/info');
}
