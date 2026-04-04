import {
  AutoProcessor,
  AutoTokenizer,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Processor,
  RawImage,
  env,
} from '@huggingface/transformers';
import sharp from 'sharp';
import {
  buildExtractionPrompt,
  buildVisionExtractionPrompt,
  type SchemaField,
} from '@text-extract-ai/shared';
import { getModelManager } from './model-manager.js';

let instance: InferenceService | null = null;

export function getInferenceService(): InferenceService {
  if (!instance) instance = new InferenceService();
  return instance;
}

export class InferenceService {
  private model: PreTrainedModel | null = null;
  private processor: Processor | null = null;
  private tokenizer: PreTrainedTokenizer | null = null;
  private loadedModelId: string | null = null;
  private device: string = 'cpu';

  isLoaded(): boolean {
    return this.model !== null;
  }

  getLoadedModelId(): string | null {
    return this.loadedModelId;
  }

  getDevice(): string {
    return this.device;
  }

  async loadModel(
    modelId: string,
    onProgress?: (progress: number) => void
  ): Promise<void> {
    // Unload previous model
    if (this.model) {
      await this.unload();
    }

    const modelManager = getModelManager();
    const isVision = modelManager.isVisionModel(modelId);

    env.cacheDir = modelManager.getModelsDir();
    env.allowLocalModels = true;

    // Detect best available device
    this.device = await this.detectDevice();
    console.log(`Loading model ${modelId} on device: ${this.device}`);

    const progressCallback = (progress: any) => {
      if (progress.status === 'progress' && progress.total && onProgress) {
        onProgress(progress.loaded / progress.total);
      }
    };

    if (isVision) {
      await this.loadVisionModel(modelId, progressCallback);
    } else {
      await this.loadTextModel(modelId, progressCallback);
    }

    this.loadedModelId = modelId;
    modelManager.setLoaded(modelId);
    onProgress?.(1);
  }

  private async detectDevice(): Promise<string> {
    // In Node.js with onnxruntime-node, check available execution providers
    try {
      const ort = await import('onnxruntime-node');
      // onnxruntime-node exposes available providers
      // Try CUDA first, then DirectML, then CPU
      // The actual provider selection happens at model load time
      // We just report what's likely available
      return 'cpu'; // Default; actual EP is selected by onnxruntime-node at load time
    } catch {
      return 'cpu';
    }
  }

  private async loadVisionModel(
    modelId: string,
    progressCallback: (progress: any) => void
  ): Promise<void> {
    // Dynamic import to get the right model class
    // Gemma 3n uses a different class than Gemma 4
    const transformers = await import('@huggingface/transformers');

    const modelOpts = {
      dtype: 'q4' as const,
      cache_dir: getModelManager().getModelsDir(),
      progress_callback: progressCallback,
    };

    // Load model, processor, and tokenizer in parallel
    const [model, processor, tokenizer] = await Promise.all([
      (transformers as any).AutoModelForImageTextToText?.from_pretrained(modelId, modelOpts)
        ?? transformers.AutoModel.from_pretrained(modelId, modelOpts),
      AutoProcessor.from_pretrained(modelId, {
        cache_dir: getModelManager().getModelsDir(),
      }),
      AutoTokenizer.from_pretrained(modelId, {
        cache_dir: getModelManager().getModelsDir(),
      }),
    ]);

    this.model = model as PreTrainedModel;
    this.processor = processor;
    this.tokenizer = tokenizer;
  }

  private async loadTextModel(
    modelId: string,
    progressCallback: (progress: any) => void
  ): Promise<void> {
    const transformers = await import('@huggingface/transformers');

    const [model, tokenizer] = await Promise.all([
      transformers.AutoModelForCausalLM.from_pretrained(modelId, {
        dtype: 'q4' as const,
        cache_dir: getModelManager().getModelsDir(),
        progress_callback: progressCallback,
      }),
      AutoTokenizer.from_pretrained(modelId, {
        cache_dir: getModelManager().getModelsDir(),
      }),
    ]);

    this.model = model as PreTrainedModel;
    this.tokenizer = tokenizer;
  }

  async extractFields(
    fileBuffer: Buffer,
    fileName: string,
    schema: SchemaField[],
    regexResults: Record<string, unknown>,
    onProgress?: (progress: number) => void
  ): Promise<Record<string, unknown>> {
    if (!this.model || !this.tokenizer) {
      throw new Error('Model not loaded');
    }

    const isVision = this.processor !== null;
    onProgress?.(0.1);

    if (isVision) {
      return this.extractWithVision(fileBuffer, fileName, schema, regexResults, onProgress);
    }
    return this.extractWithText(fileBuffer, schema, regexResults, onProgress);
  }

  private async extractWithVision(
    fileBuffer: Buffer,
    fileName: string,
    schema: SchemaField[],
    regexResults: Record<string, unknown>,
    onProgress?: (progress: number) => void
  ): Promise<Record<string, unknown>> {
    const prompt = buildVisionExtractionPrompt(schema, regexResults);

    // Convert file buffer to image using sharp
    const imageBuffer = await sharp(fileBuffer)
      .resize(1024, 1024, { fit: 'inside', withoutEnlargement: true })
      .png()
      .toBuffer();

    const image = await RawImage.fromBlob(new Blob([imageBuffer], { type: 'image/png' }));
    onProgress?.(0.3);

    const content = [
      { type: 'image' as const, image },
      { type: 'text' as const, text: prompt },
    ];

    const messages = [{ role: 'user', content }];

    let lastRaw = '';
    const maxRetries = 2;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const textInput = this.tokenizer!.apply_chat_template(messages, {
        tokenize: false,
        add_generation_prompt: true,
      }) as string;

      const inputs = await this.processor!(textInput, [image], {
        return_tensors: 'pt',
      });

      onProgress?.(0.5);

      const output = await (this.model as any).generate({
        ...inputs,
        max_new_tokens: 4096,
        temperature: 0.2,
        do_sample: true,
      });

      onProgress?.(0.9);

      const inputLength = inputs.input_ids.dims[1];
      const generatedIds = output.slice(null, [inputLength, null]);
      const raw = this.tokenizer!.batch_decode(generatedIds, {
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

    throw new Error(`Model returned invalid JSON after ${maxRetries + 1} attempts. Raw: ${lastRaw.slice(0, 200)}`);
  }

  private async extractWithText(
    fileBuffer: Buffer,
    schema: SchemaField[],
    regexResults: Record<string, unknown>,
    onProgress?: (progress: number) => void
  ): Promise<Record<string, unknown>> {
    const text = fileBuffer.toString('utf-8');
    const maxChars = 3000; // More generous than browser since we have more memory
    const truncated = text.length > maxChars ? text.slice(0, maxChars) + '\n[…truncated]' : text;
    const prompt = buildExtractionPrompt(truncated, schema, regexResults);

    onProgress?.(0.3);

    const messages = [{ role: 'user' as const, content: prompt }];

    let lastRaw = '';
    const maxRetries = 2;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const textInput = this.tokenizer!.apply_chat_template(messages, {
        tokenize: false,
        add_generation_prompt: true,
      }) as string;

      const inputIds = this.tokenizer!.encode(textInput);

      onProgress?.(0.5);

      const output = await (this.model as any).generate({
        input_ids: inputIds,
        max_new_tokens: 2048,
        temperature: 0.2,
        do_sample: true,
      });

      onProgress?.(0.9);

      const generatedIds = output.slice(null, [inputIds.dims?.[1] ?? inputIds.length, null]);
      const raw = this.tokenizer!.batch_decode(generatedIds, {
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

    throw new Error(`Model returned invalid JSON after ${maxRetries + 1} attempts. Raw: ${lastRaw.slice(0, 200)}`);
  }

  async unload(): Promise<void> {
    if (this.model) {
      try { await (this.model as any).dispose(); } catch { /* ignore */ }
      this.model = null;
    }
    this.processor = null;
    this.tokenizer = null;
    const previousId = this.loadedModelId;
    this.loadedModelId = null;
    if (previousId) {
      getModelManager().setLoaded(null);
    }
  }
}
