import { app, BrowserWindow } from 'electron';
import { createTray } from './tray.js';
import { startServer, stopServer } from './server.js';
import { getModelManager } from './model-manager.js';

let modelsWindow: BrowserWindow | null = null;

app.whenReady().then(async () => {
  const modelManager = getModelManager();
  const { port } = await startServer();

  createTray({
    port,
    onShowModels: () => {
      if (modelsWindow && !modelsWindow.isDestroyed()) {
        modelsWindow.focus();
        return;
      }
      modelsWindow = new BrowserWindow({
        width: 520,
        height: 480,
        title: 'Text Extract AI — Models',
        resizable: true,
        webPreferences: {
          nodeIntegration: false,
          contextIsolation: true,
        },
      });
      modelsWindow.loadURL(`http://127.0.0.1:${port}/ui/models`);
      modelsWindow.on('closed', () => { modelsWindow = null; });
    },
    onQuit: () => {
      stopServer();
      app.quit();
    },
  });

  console.log(`Text Extract AI Companion running on port ${port}`);
});

app.on('window-all-closed', (e: Event) => {
  // Keep running as tray app even when all windows are closed
  e.preventDefault();
});
