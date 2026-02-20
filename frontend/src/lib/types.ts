export type Category = 'sound_fx' | 'music' | 'speech';

export interface AudioModel {
  id: string;
  name: string;
  category: Category;
  library: string;
  hf_repo: string;
  size_gb: number;
  sample_rate: number;
  is_loaded: boolean;
  description: string;
}

export interface ModelStatus {
  id: string;
  is_loaded: boolean;
  device: string | null;
}

export type LoadPhase = 'checking' | 'downloading' | 'loading' | 'moving' | 'warming' | 'ready' | 'error';

export interface LoadProgress {
  phase: LoadPhase;
  progress: number;
  detail: string;
}

export interface GenerateParams {
  model_id: string;
  prompt: string;
  duration: number;
  guidance_scale: number;
  num_inference_steps: number;
  negative_prompt?: string;
  speaker?: string;
  voice_description?: string;
}

export interface HistoryEntry {
  id: string;
  model_id: string;
  model_name: string;
  category: Category;
  prompt: string;
  audioUrl: string;
  duration: number;
  generationTime: number;
  sampleRate: number;
  timestamp: Date;
}

export type GeneratePhase = 'generating' | 'encoding' | 'complete' | 'error';

export interface GenerateProgress {
  phase: GeneratePhase;
  step?: number;
  total_steps?: number;
  progress?: number;
  audio_id?: string;
  duration?: number;
  sample_rate?: number;
  generation_time?: number;
  detail?: string;
  cached?: boolean;
}

export interface SystemInfo {
  platform: string;
  platform_version: string;
  machine: string;
  python_version: string;
  torch_version: string;
  device: {
    type: string;
    name: string;
    vram_gb: number | null;
  };
  memory: {
    total_gb: number | null;
    available_gb: number | null;
  };
}
