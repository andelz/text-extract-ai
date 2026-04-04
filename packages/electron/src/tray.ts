import { Tray, Menu, nativeImage } from 'electron';

let tray: Tray | null = null;

interface TrayOptions {
  port: number;
  onShowModels: () => void;
  onQuit: () => void;
}

export function createTray(opts: TrayOptions): void {
  // Create a simple 16x16 tray icon (blue square)
  const icon = nativeImage.createFromBuffer(
    Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAMklEQVQ4T2NkYPj/n4EBFTAyMjIwMDKiizMwMDAwYtOAIodNA7ogmhwjuiCaHAMDAwMAp1oIEQ4VuScAAAAASUVORK5CYII=',
      'base64'
    )
  );

  tray = new Tray(icon);
  tray.setToolTip(`Text Extract AI Companion — port ${opts.port}`);

  const contextMenu = Menu.buildFromTemplate([
    {
      label: `Status: Running (port ${opts.port})`,
      enabled: false,
    },
    { type: 'separator' },
    {
      label: 'Models...',
      click: opts.onShowModels,
    },
    { type: 'separator' },
    {
      label: 'Quit',
      click: opts.onQuit,
    },
  ]);

  tray.setContextMenu(contextMenu);
}

export function updateTrayStatus(status: string): void {
  if (tray) {
    tray.setToolTip(`Text Extract AI — ${status}`);
  }
}
