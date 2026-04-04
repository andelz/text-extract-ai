import { Injectable, signal, computed, type OnDestroy } from '@angular/core';
import type { SchemaField, ExtractionResult } from '@text-extract-ai/shared';

export interface CompanionModelInfo {
  id: string;
  label: string;
  size: string;
  status: 'available' | 'downloading' | 'downloaded' | 'loaded';
  vision: boolean;
}

export interface CompanionHealth {
  status: string;
  version: string;
  models: CompanionModelInfo[];
  inference: {
    loaded: boolean;
    modelId: string | null;
    device: string;
  };
}

type WsEventHandler = (event: string, data: any) => void;

const DEFAULT_PORT = 32189;
const MAX_PORT = 32199;
const HEALTH_TIMEOUT_MS = 800;
const RECONNECT_INTERVAL_MS = 30_000;

@Injectable({ providedIn: 'root' })
export class CompanionService implements OnDestroy {
  /** Whether the companion app is reachable */
  readonly connected = signal(false);
  /** Health data from the companion */
  readonly health = signal<CompanionHealth | null>(null);
  /** Current port the companion is running on */
  readonly port = signal(DEFAULT_PORT);
  /** Current extraction progress (0-1) */
  readonly extractionProgress = signal(0);
  /** Whether extraction is in progress */
  readonly extracting = signal(false);

  readonly models = computed(() => this.health()?.models ?? []);
  readonly loadedModel = computed(() => this.health()?.inference?.modelId ?? null);
  readonly inferenceDevice = computed(() => this.health()?.inference?.device ?? null);

  private ws: WebSocket | null = null;
  private reconnectTimer: ReturnType<typeof setInterval> | null = null;
  private swRegistration: ServiceWorkerRegistration | null = null;
  private eventHandlers: WsEventHandler[] = [];

  constructor() {
    this.init();
  }

  ngOnDestroy(): void {
    this.disconnectWs();
    if (this.reconnectTimer) {
      clearInterval(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  // ─── Initialization ───────────────────────────────────────────────────

  private async init(): Promise<void> {
    await this.registerServiceWorker();
    await this.discover();

    // Periodically re-check if companion comes online
    this.reconnectTimer = setInterval(() => {
      if (!this.connected()) {
        this.discover();
      }
    }, RECONNECT_INTERVAL_MS);
  }

  private async registerServiceWorker(): Promise<void> {
    if (!('serviceWorker' in navigator)) return;

    try {
      this.swRegistration = await navigator.serviceWorker.register('/companion-sw.js', {
        scope: '/',
      });
      await navigator.serviceWorker.ready;
    } catch (err) {
      console.warn('Failed to register companion service worker:', err);
    }
  }

  private setCompanionPort(port: number): void {
    this.port.set(port);
    // Notify the service worker of the port
    if (this.swRegistration?.active) {
      this.swRegistration.active.postMessage({
        type: 'SET_COMPANION_PORT',
        port,
      });
    }
  }

  // ─── Discovery ────────────────────────────────────────────────────────

  async discover(): Promise<boolean> {
    // Try ports in range via the service worker proxy
    for (let port = DEFAULT_PORT; port <= MAX_PORT; port++) {
      try {
        // Use the SW proxy path
        this.setCompanionPort(port);
        const response = await fetch('/companion/health', {
          signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
        });

        if (response.ok) {
          const data: CompanionHealth = await response.json();
          this.health.set(data);
          this.connected.set(true);
          this.connectWs(port);
          return true;
        }
      } catch {
        // Port not available, try next
      }
    }

    // Also try direct fetch (works in development on localhost)
    for (let port = DEFAULT_PORT; port <= MAX_PORT; port++) {
      try {
        const response = await fetch(`http://127.0.0.1:${port}/health`, {
          signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
        });

        if (response.ok) {
          const data: CompanionHealth = await response.json();
          this.setCompanionPort(port);
          this.health.set(data);
          this.connected.set(true);
          this.connectWs(port);
          return true;
        }
      } catch {
        // Port not available, try next
      }
    }

    this.connected.set(false);
    this.health.set(null);
    return false;
  }

  // ─── WebSocket ────────────────────────────────────────────────────────

  private connectWs(port: number): void {
    this.disconnectWs();

    try {
      this.ws = new WebSocket(`ws://127.0.0.1:${port}/ws`);

      this.ws.onmessage = (event) => {
        try {
          const { event: evtName, data } = JSON.parse(event.data);
          this.handleWsEvent(evtName, data);
        } catch { /* ignore malformed messages */ }
      };

      this.ws.onclose = () => {
        this.ws = null;
        // Don't immediately reconnect — let the periodic check handle it
      };

      this.ws.onerror = () => {
        this.ws?.close();
      };
    } catch {
      // WebSocket connection failed
    }
  }

  private disconnectWs(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  private handleWsEvent(event: string, data: any): void {
    switch (event) {
      case 'extraction:progress':
        this.extractionProgress.set(data.progress ?? 0);
        break;
      case 'extraction:complete':
        this.extractionProgress.set(1);
        this.extracting.set(false);
        // Refresh health to get updated model status
        this.refreshHealth();
        break;
      case 'extraction:error':
        this.extracting.set(false);
        break;
      case 'model:download-progress':
      case 'model:load-progress':
        // Refresh health to update model statuses
        this.refreshHealth();
        break;
    }

    // Notify external handlers
    for (const handler of this.eventHandlers) {
      handler(event, data);
    }
  }

  onWsEvent(handler: WsEventHandler): () => void {
    this.eventHandlers.push(handler);
    return () => {
      const idx = this.eventHandlers.indexOf(handler);
      if (idx >= 0) this.eventHandlers.splice(idx, 1);
    };
  }

  // ─── API Methods ──────────────────────────────────────────────────────

  private async refreshHealth(): Promise<void> {
    try {
      const response = await fetch('/companion/health', {
        signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
      });
      if (response.ok) {
        this.health.set(await response.json());
      }
    } catch { /* ignore */ }
  }

  async extract(
    file: File,
    schema: SchemaField[]
  ): Promise<{ extraction: Record<string, unknown>; method: Record<string, string> }> {
    if (!this.connected()) {
      throw new Error('Companion not connected');
    }

    this.extracting.set(true);
    this.extractionProgress.set(0);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('schema', JSON.stringify(schema));

    const response = await fetch('/companion/extract', {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      this.extracting.set(false);
      const err = await response.json().catch(() => ({ error: 'Extraction failed' }));
      throw new Error(err.error);
    }

    const result = await response.json();
    this.extracting.set(false);
    return result;
  }

  async downloadModel(modelId: string): Promise<void> {
    await fetch(`/companion/models/${encodeURIComponent(modelId)}/download`, {
      method: 'POST',
    });
    await this.refreshHealth();
  }

  async loadModel(modelId: string): Promise<void> {
    await fetch(`/companion/models/${encodeURIComponent(modelId)}/load`, {
      method: 'POST',
    });
    await this.refreshHealth();
  }

  async deleteModel(modelId: string): Promise<void> {
    await fetch(`/companion/models/${encodeURIComponent(modelId)}`, {
      method: 'DELETE',
    });
    await this.refreshHealth();
  }
}
