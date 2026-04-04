import { app } from 'electron';
import fs from 'node:fs';
import path from 'node:path';

export interface ModelInfo {
  id: string;
  label: string;
  size: string;
  backend: 'native';
  vision: boolean;
  status: 'available' | 'downloading' | 'downloaded' | 'loaded';
}

const AVAILABLE_MODELS: Omit<ModelInfo, 'status'>[] = [
  {
    id: 'onnx-community/gemma-3n-E2B-it-ONNX',
    label: 'Gemma 3n E2B — vision (~1.5 GB)',
    size: '~1.5 GB',
    backend: 'native',
    vision: true,
  },
  {
    id: 'onnx-community/gemma-3-1b-it-ONNX',
    label: 'Gemma 3 1B — text-only (~500 MB)',
    size: '~500 MB',
    backend: 'native',
    vision: false,
  },
];

let instance: ModelManager | null = null;

export function getModelManager(): ModelManager {
  if (!instance) instance = new ModelManager();
  return instance;
}

export class ModelManager {
  private modelsDir: string;
  private loadedModelId: string | null = null;

  constructor() {
    this.modelsDir = path.join(app.getPath('userData'), 'models');
    fs.mkdirSync(this.modelsDir, { recursive: true });
  }

  getModelsDir(): string {
    return this.modelsDir;
  }

  setLoaded(modelId: string | null): void {
    this.loadedModelId = modelId;
  }

  listModels(): ModelInfo[] {
    return AVAILABLE_MODELS.map((m) => ({
      ...m,
      status: this.getModelStatus(m.id),
    }));
  }

  getModelStatus(modelId: string): ModelInfo['status'] {
    if (this.loadedModelId === modelId) return 'loaded';
    const modelDir = path.join(this.modelsDir, modelId.replace('/', '__'));
    if (fs.existsSync(modelDir) && fs.readdirSync(modelDir).length > 0) {
      return 'downloaded';
    }
    return 'available';
  }

  isVisionModel(modelId: string): boolean {
    return AVAILABLE_MODELS.find((m) => m.id === modelId)?.vision ?? false;
  }

  async downloadModel(
    modelId: string,
    onProgress?: (progress: number) => void
  ): Promise<string> {
    const modelDir = path.join(this.modelsDir, modelId.replace('/', '__'));
    fs.mkdirSync(modelDir, { recursive: true });

    // Use @huggingface/transformers to download model files
    // The library handles caching and progress internally
    // We set cache_dir to our models directory
    const { env } = await import('@huggingface/transformers');
    env.cacheDir = this.modelsDir;
    env.allowLocalModels = true;

    // Trigger a pretrained model download (this downloads all needed files)
    // The actual model loading happens in inference.ts
    // For download-only, we use AutoTokenizer as a lightweight way to trigger caching
    const { AutoTokenizer } = await import('@huggingface/transformers');
    await AutoTokenizer.from_pretrained(modelId, {
      cache_dir: this.modelsDir,
      progress_callback: (progress: any) => {
        if (progress.status === 'progress' && progress.total && onProgress) {
          onProgress(progress.loaded / progress.total);
        }
      },
    });

    onProgress?.(1);
    return modelDir;
  }

  async deleteModel(modelId: string): Promise<void> {
    if (this.loadedModelId === modelId) {
      throw new Error('Cannot delete a currently loaded model. Unload it first.');
    }
    const modelDir = path.join(this.modelsDir, modelId.replace('/', '__'));
    if (fs.existsSync(modelDir)) {
      fs.rmSync(modelDir, { recursive: true, force: true });
    }
    // Also remove from HF cache
    const cacheDir = path.join(this.modelsDir, 'models--' + modelId.replace('/', '--'));
    if (fs.existsSync(cacheDir)) {
      fs.rmSync(cacheDir, { recursive: true, force: true });
    }
  }
}
