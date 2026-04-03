import { Injectable, signal, computed } from '@angular/core';
import {
  AutoProcessor,
  AutoTokenizer,
  Gemma4ForConditionalGeneration,
  RawImage,
  pipeline,
  type TextGenerationPipeline,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Processor,
  env,
} from '@huggingface/transformers';
import { buildExtractionPrompt, buildVisionExtractionPrompt } from './extract';
import type { SchemaField } from './parse.service';

export type LlmStatus = 'idle' | 'downloading' | 'loading' | 'ready' | 'extracting' | 'error';
export type LlmBackend = 'webgpu' | 'wasm';

export interface ModelOption {
  id: string;
  label: string;
  size: string;
  backend: LlmBackend;
}

export interface DeviceCapability {
  label: string;
  value: string;
  status: 'good' | 'warn' | 'bad';
  explanation: string;
}

export interface ModelCompatibility {
  model: ModelOption;
  compatible: boolean;
  reason: string;
}

/** Gemma 4 — vision-capable, WebGPU only (q4f16 uses GatherBlockQuantized, no WASM support) */
const WEBGPU_MODELS: ModelOption[] = [
  { id: 'onnx-community/gemma-4-E2B-it-ONNX', label: 'Gemma 4 E2B — vision (~1.5 GB)', size: '~1.5 GB', backend: 'webgpu' },
  { id: 'onnx-community/gemma-4-E4B-it-ONNX', label: 'Gemma 4 E4B — vision (~2.5 GB)', size: '~2.5 GB', backend: 'webgpu' },
];

/** SmolLM2 — text-only, WASM fallback (works reliably on CPU) */
const WASM_MODELS: ModelOption[] = [
  { id: 'HuggingFaceTB/SmolLM2-360M-Instruct', label: 'SmolLM2 360M — text (~200 MB)', size: '~200 MB', backend: 'wasm' },
  { id: 'HuggingFaceTB/SmolLM2-1.7B-Instruct', label: 'SmolLM2 1.7B — text (~1 GB)', size: '~1 GB', backend: 'wasm' },
];

@Injectable({ providedIn: 'root' })
export class LocalLlmService {
  readonly status = signal<LlmStatus>('idle');
  readonly progress = signal(0);
  readonly progressText = signal('');
  readonly errorMessage = signal('');
  readonly selectedModelId = signal('');
  readonly hasWebGpu = signal(false);
  readonly webGpuInfo = signal('');
  readonly backend = signal<LlmBackend>('wasm');
  readonly isReady = computed(() => this.status() === 'ready');
  readonly isVision = computed(() => this.backend() === 'webgpu');

  readonly availableModels = computed<ModelOption[]>(() =>
    this.hasWebGpu() ? WEBGPU_MODELS : WASM_MODELS
  );

  readonly deviceCapabilities = signal<DeviceCapability[]>([]);
  readonly modelCompatibility = signal<ModelCompatibility[]>([]);

  // Gemma 4 (WebGPU vision)
  private gemma4Model: PreTrainedModel | null = null;
  private gemma4Processor: Processor | null = null;
  private gemma4Tokenizer: PreTrainedTokenizer | null = null;

  // Gemma 3 (WASM text-only)
  private cpuPipeline: TextGenerationPipeline | null = null;

  private static readonly STORAGE_KEY = 'llm-loaded-model';

  constructor() {
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    this.detectWebGpu().then(() => this.autoLoad());
  }

  private async autoLoad(): Promise<void> {
    const savedId = localStorage.getItem(LocalLlmService.STORAGE_KEY);
    if (!savedId) return;
    if (!this.availableModels().some(m => m.id === savedId)) {
      localStorage.removeItem(LocalLlmService.STORAGE_KEY);
      return;
    }
    try {
      this.selectedModelId.set(savedId);
      await this.loadModel(savedId);
    } catch {
      localStorage.removeItem(LocalLlmService.STORAGE_KEY);
    }
  }

  private async detectWebGpu(): Promise<void> {
    const caps: DeviceCapability[] = [];

    // Browser check
    const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
    const isChrome = ua.includes('Chrome') && !ua.includes('Edg');
    const isEdge = ua.includes('Edg');
    const isFirefox = ua.includes('Firefox');
    const isSafari = ua.includes('Safari') && !ua.includes('Chrome');
    const browserName = isEdge ? 'Edge' : isChrome ? 'Chrome' : isFirefox ? 'Firefox' : isSafari ? 'Safari' : 'Unknown';
    caps.push({
      label: 'Browser',
      value: browserName,
      status: (isChrome || isEdge) ? 'good' : isFirefox ? 'warn' : 'bad',
      explanation: (isChrome || isEdge)
        ? 'Chrome/Edge have the best WebGPU and WASM support for in-browser AI.'
        : isFirefox
          ? 'Firefox has limited WebGPU support (behind a flag). WASM models will work fine.'
          : 'Safari has experimental WebGPU support. Some models may not work. Chrome or Edge is recommended.',
    });

    // Device memory (RAM)
    const deviceMemoryGB = (navigator as any).deviceMemory as number | undefined;
    if (deviceMemoryGB) {
      caps.push({
        label: 'System RAM (reported)',
        value: `${deviceMemoryGB} GB`,
        status: deviceMemoryGB >= 8 ? 'good' : deviceMemoryGB >= 4 ? 'warn' : 'bad',
        explanation: deviceMemoryGB >= 8
          ? 'Enough RAM for all available models.'
          : deviceMemoryGB >= 4
            ? 'Smaller models should work. Larger models may cause the browser tab to crash.'
            : 'Very limited RAM. Only the smallest models may work.',
      });
    } else {
      caps.push({
        label: 'System RAM',
        value: 'Not reported',
        status: 'warn',
        explanation: 'This browser does not expose device memory info. Cannot estimate RAM constraints.',
      });
    }

    // Hardware concurrency (CPU cores)
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 0;
    if (cores) {
      caps.push({
        label: 'CPU threads',
        value: `${cores}`,
        status: cores >= 8 ? 'good' : cores >= 4 ? 'warn' : 'bad',
        explanation: cores >= 8
          ? 'Plenty of CPU threads for WASM model inference.'
          : cores >= 4
            ? 'Adequate for WASM models, but inference may be slow for larger models.'
            : 'Limited CPU threads. WASM inference will be slow. Prefer smaller models.',
      });
    }

    // WebGPU detection
    if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
      caps.push({
        label: 'WebGPU',
        value: 'Not available',
        status: 'bad',
        explanation: 'This browser does not support WebGPU. Vision models (Gemma 4) require WebGPU. Text-only WASM models still work.',
      });
      this.webGpuInfo.set('WebGPU not available — using SmolLM2 text extraction (WASM)');
      this.initWasmDefaults();
      this.deviceCapabilities.set(caps);
      this.buildModelCompatibility(caps);
      return;
    }

    try {
      const adapter = await (navigator as any).gpu.requestAdapter();
      if (!adapter) {
        caps.push({
          label: 'WebGPU',
          value: 'No adapter found',
          status: 'bad',
          explanation: 'WebGPU API is present but no GPU adapter was found. This can happen with outdated drivers or in VMs without GPU passthrough.',
        });
        this.webGpuInfo.set('No WebGPU adapter found — using SmolLM2 text extraction (WASM)');
        this.initWasmDefaults();
        this.deviceCapabilities.set(caps);
        this.buildModelCompatibility(caps);
        return;
      }

      const info = await adapter.requestAdapterInfo();
      const gpuLabel = `${info.vendor} — ${info.architecture || info.description || 'GPU detected'}`;
      this.hasWebGpu.set(true);
      this.backend.set('webgpu');
      this.selectedModelId.set(WEBGPU_MODELS[0].id);
      this.webGpuInfo.set(gpuLabel);

      caps.push({
        label: 'WebGPU',
        value: gpuLabel,
        status: 'good',
        explanation: 'WebGPU is available. Vision models (Gemma 4) can run directly on the GPU for fast inference.',
      });

      // GPU buffer size as VRAM proxy
      const maxBuffer = adapter.limits?.maxBufferSize;
      if (maxBuffer) {
        const maxBufferGB = maxBuffer / (1024 ** 3);
        caps.push({
          label: 'Max GPU buffer',
          value: `${maxBufferGB.toFixed(1)} GB`,
          status: maxBufferGB >= 2 ? 'good' : maxBufferGB >= 1 ? 'warn' : 'bad',
          explanation: maxBufferGB >= 2
            ? 'Large GPU buffer — all available WebGPU models should fit.'
            : maxBufferGB >= 1
              ? 'Moderate GPU buffer. The smaller Gemma 4 E2B model should work; E4B may fail.'
              : 'Very small GPU buffer. WebGPU models may not load. Try WASM models instead.',
        });
      }

      // fp16 shader support
      const features = adapter.features ? [...adapter.features] : [];
      const hasFp16 = features.includes('shader-f16');
      caps.push({
        label: 'FP16 shaders',
        value: hasFp16 ? 'Supported' : 'Not supported',
        status: hasFp16 ? 'good' : 'warn',
        explanation: hasFp16
          ? 'GPU supports half-precision (f16) shaders, which is required for the quantized Gemma 4 models.'
          : 'GPU does not advertise f16 shader support. Quantized WebGPU models (q4f16) may fail to load. WASM models are not affected.',
      });

    } catch {
      caps.push({
        label: 'WebGPU',
        value: 'Detection failed',
        status: 'bad',
        explanation: 'An error occurred probing WebGPU. This can happen with driver issues. WASM models will still work.',
      });
      this.webGpuInfo.set('WebGPU detection failed — using SmolLM2 text extraction (WASM)');
      this.initWasmDefaults();
    }

    this.deviceCapabilities.set(caps);
    this.buildModelCompatibility(caps);
  }

  private buildModelCompatibility(caps: DeviceCapability[]): void {
    const allModels = [...WEBGPU_MODELS, ...WASM_MODELS];
    const webgpuCap = caps.find(c => c.label === 'WebGPU');
    const fp16Cap = caps.find(c => c.label === 'FP16 shaders');
    const bufferCap = caps.find(c => c.label === 'Max GPU buffer');
    const ramCap = caps.find(c => c.label === 'System RAM (reported)');

    const compat: ModelCompatibility[] = allModels.map(model => {
      if (model.backend === 'webgpu') {
        if (!webgpuCap || webgpuCap.status === 'bad') {
          return { model, compatible: false, reason: 'Requires WebGPU, which is not available on this device.' };
        }
        if (fp16Cap && fp16Cap.status !== 'good') {
          return { model, compatible: false, reason: 'Requires FP16 shader support (shader-f16), which this GPU does not advertise.' };
        }
        if (bufferCap && bufferCap.status === 'bad') {
          return { model, compatible: false, reason: 'GPU buffer too small to hold this model.' };
        }
        if (model.id.includes('E4B') && bufferCap && bufferCap.status === 'warn') {
          return { model, compatible: false, reason: 'GPU buffer may be too small for the larger E4B model. Try E2B instead.' };
        }
        return { model, compatible: true, reason: 'WebGPU and FP16 are available. This model should load successfully.' };
      }

      // WASM models
      const ramGB = ramCap ? parseFloat(ramCap.value) : 8;
      if (model.id.includes('1.7B') && ramGB < 4) {
        return { model, compatible: false, reason: 'The 1.7B model needs ~1 GB in memory plus overhead. With under 4 GB RAM this may crash the tab.' };
      }
      return { model, compatible: true, reason: 'WASM models run on the CPU and work in all modern browsers.' };
    });

    this.modelCompatibility.set(compat);
  }

  private initWasmDefaults(): void {
    this.backend.set('wasm');
    this.selectedModelId.set(WASM_MODELS[0].id);
  }

  async loadModel(modelId?: string): Promise<void> {
    const id = modelId ?? this.selectedModelId();
    this.selectedModelId.set(id);
    this.status.set('loading');
    this.progress.set(0);
    this.errorMessage.set('');

    const model = [...WEBGPU_MODELS, ...WASM_MODELS].find(m => m.id === id);
    const isWasm = model?.backend === 'wasm';

    try {
      if (isWasm) {
        await this.loadWasmModel(id);
      } else {
        await this.loadGemma4Model(id);
      }
      this.backend.set(isWasm ? 'wasm' : 'webgpu');
      this.status.set('ready');
      this.progress.set(1);
      this.progressText.set('Model ready');
      localStorage.setItem(LocalLlmService.STORAGE_KEY, id);
    } catch (err) {
      this.status.set('error');
      this.errorMessage.set((err as Error).message);
      throw err;
    }
  }

  private async loadGemma4Model(id: string): Promise<void> {
    this.progressText.set('Loading Gemma 4 model...');

    const progressCallback = (progress: any) => {
      if (progress.status === 'initiate') {
        this.progressText.set(`Loading ${progress.file ?? 'model'}...`);
      } else if (progress.status === 'download') {
        this.status.set('downloading');
        this.progressText.set(`Downloading ${progress.file ?? 'model'}...`);
      } else if (progress.status === 'progress' && progress.total) {
        const pct = progress.loaded / progress.total;
        this.progress.set(pct);
        this.progressText.set(`Downloading: ${Math.round(pct * 100)}%`);
      } else if (progress.status === 'done') {
        this.progressText.set('Loading...');
      }
    };

    const [model, processor, tokenizer] = await Promise.all([
      Gemma4ForConditionalGeneration.from_pretrained(id, {
        dtype: 'q4f16',
        device: 'webgpu',
        progress_callback: progressCallback,
      }),
      AutoProcessor.from_pretrained(id),
      AutoTokenizer.from_pretrained(id),
    ]);

    this.gemma4Model = model as PreTrainedModel;
    this.gemma4Processor = processor;
    this.gemma4Tokenizer = tokenizer;
  }

  private async loadWasmModel(id: string): Promise<void> {
    this.progressText.set('Loading SmolLM2 model...');
    let isDownloading = false;

    this.cpuPipeline = (await pipeline('text-generation', id, {
      dtype: 'q4',
      device: 'wasm',
      progress_callback: (progress: any) => {
        if (progress.status === 'initiate') {
          this.progressText.set(`Loading ${progress.file ?? 'model'}...`);
        } else if (progress.status === 'download') {
          isDownloading = true;
          this.status.set('downloading');
          this.progressText.set(`Downloading ${progress.file ?? 'model'}...`);
        } else if (progress.status === 'progress' && progress.total) {
          const pct = progress.loaded / progress.total;
          this.progress.set(pct);
          if (isDownloading) {
            this.progressText.set(`Downloading: ${Math.round(pct * 100)}%`);
          } else {
            this.progressText.set(`Loading from cache: ${Math.round(pct * 100)}%`);
          }
        } else if (progress.status === 'done') {
          isDownloading = false;
        } else if (progress.status === 'ready') {
          this.status.set('loading');
          this.progressText.set('Initializing WASM runtime...');
        }
      },
    })) as TextGenerationPipeline;
  }

  /**
   * WebGPU: Gemma 4 vision — sends page images directly to the model.
   * WASM:   Gemma 3 text  — sends extracted text to the model.
   */
  async extractFields(
    text: string,
    schema: SchemaField[],
    regexResults: Record<string, unknown>,
    pageImages?: Blob[]
  ): Promise<Record<string, unknown>> {
    if (!this.gemma4Model && !this.cpuPipeline) throw new Error('Model not loaded');

    this.status.set('extracting');
    try {
      if (this.gemma4Model && pageImages?.length) {
        return await this.extractWithVision(pageImages, schema, regexResults);
      }
      // WASM fallback: text-based extraction
      const maxChars = 1500;
      const truncatedText = text.length > maxChars ? text.slice(0, maxChars) + '\n[…truncated]' : text;
      const prompt = buildExtractionPrompt(truncatedText, schema, regexResults);
      return await this.extractWithText(prompt);
    } finally {
      this.status.set('ready');
    }
  }

  private async extractWithVision(
    pageImages: Blob[],
    schema: SchemaField[],
    regexResults: Record<string, unknown>
  ): Promise<Record<string, unknown>> {
    const prompt = buildVisionExtractionPrompt(schema, regexResults);

    const images: RawImage[] = [];
    for (const blob of pageImages) {
      const url = URL.createObjectURL(blob);
      try {
        images.push(await RawImage.fromURL(url));
      } finally {
        URL.revokeObjectURL(url);
      }
    }

    const content: Array<{ type: string; image?: RawImage; text?: string }> = [
      ...images.map(image => ({ type: 'image' as const, image })),
      { type: 'text' as const, text: prompt },
    ];

    const messages = [{ role: 'user', content }];

    let lastRaw = '';
    const maxRetries = 2;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const textInput = this.gemma4Tokenizer!.apply_chat_template(messages, {
        tokenize: false,
        add_generation_prompt: true,
      }) as string;

      const inputs = await this.gemma4Processor!(textInput, images, {
        return_tensors: 'pt',
      });

      const output = await (this.gemma4Model as any).generate({
        ...inputs,
        max_new_tokens: 4096,
        temperature: 0.2,
        do_sample: true,
      });

      const inputLength = inputs.input_ids.dims[1];
      const generatedIds = output.slice(null, [inputLength, null]);
      const raw = this.gemma4Tokenizer!.batch_decode(generatedIds, {
        skip_special_tokens: true,
      })[0] ?? '';

      try {
        const parsed = JSON.parse(raw.replace(/^```(?:json)?\n?|\n?```$/g, '').trim());
        if (parsed && typeof parsed === 'object' && Object.keys(parsed).length > 0) {
          return parsed;
        }
      } catch {
        // retry
      }
      lastRaw = raw;
    }
    throw new Error(`Model returned invalid JSON after ${maxRetries + 1} attempts. Raw output: ${lastRaw.slice(0, 200)}`);
  }

  private async extractWithText(prompt: string): Promise<Record<string, unknown>> {
    let lastRaw = '';
    const maxRetries = 2;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const messages = [{ role: 'user' as const, content: prompt }];
      const output = await this.cpuPipeline!(messages, {
        max_new_tokens: 512,
        temperature: 0.2,
        return_full_text: false,
      });
      const content = (output as any)[0]?.generated_text?.at(-1)?.content
        ?? (output as any)[0]?.generated_text ?? '';
      lastRaw = String(content);
      try {
        const parsed = JSON.parse(lastRaw.replace(/^```(?:json)?\n?|\n?```$/g, '').trim());
        if (parsed && typeof parsed === 'object' && Object.keys(parsed).length > 0) {
          return parsed;
        }
      } catch {
        // retry
      }
    }
    throw new Error(`Model returned invalid JSON after ${maxRetries + 1} attempts. Raw output: ${lastRaw.slice(0, 200)}`);
  }

  async unload(): Promise<void> {
    if (this.gemma4Model) {
      await (this.gemma4Model as any).dispose();
      this.gemma4Model = null;
      this.gemma4Processor = null;
      this.gemma4Tokenizer = null;
    }
    if (this.cpuPipeline) {
      await this.cpuPipeline.dispose();
      this.cpuPipeline = null;
    }
    this.status.set('idle');
    this.progress.set(0);
    localStorage.removeItem(LocalLlmService.STORAGE_KEY);
  }
}
