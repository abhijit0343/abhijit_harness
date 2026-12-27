import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { app, BrowserWindow, Menu, dialog, ipcMain, nativeTheme, shell } from 'electron';
import { createAbhiServer } from '../src/app.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const ICON_PATH = path.join(ROOT, 'assets', 'icon.png');
const DEV = Boolean(process.env.ABHI_DEVTOOLS);

app.setName('Abhi');
if (process.env.ABHI_REMOTE_DEBUG_PORT) {
  app.commandLine.appendSwitch('remote-debugging-port', String(process.env.ABHI_REMOTE_DEBUG_PORT));
}

let mainWindow = null;
let serverHandle = null;
let baseUrl = null;

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  });
}

function windowFor(event) {
  return BrowserWindow.fromWebContents(event.sender);
}

function registerIpc() {
  ipcMain.on('window:minimize', (event) => {
    windowFor(event)?.minimize();
  });
  ipcMain.on('window:toggle-maximize', (event) => {
    const win = windowFor(event);
    if (!win) return;
    if (win.isMaximized()) win.unmaximize();
    else win.maximize();
  });
  ipcMain.on('window:close', (event) => {
    windowFor(event)?.close();
  });
  ipcMain.on('window:is-maximized-sync', (event) => {
    event.returnValue = Boolean(windowFor(event)?.isMaximized());
  });
  ipcMain.handle('dialog:pick-folder', async (event, startPath) => {
    const win = windowFor(event);
    const fallback = app.getPath('home');
    let defaultPath = fallback;
    if (typeof startPath === 'string' && startPath.trim()) {
      let candidate = startPath.trim();
      if (candidate.startsWith('~')) candidate = path.join(app.getPath('home'), candidate.slice(1));
      try {
        const stat = fs.statSync(candidate);
        defaultPath = stat.isDirectory() ? candidate : path.dirname(candidate);
      } catch {
        // Fall back to home when the typed path does not exist.
      }
    }
    const options = {
      title: 'Choose a folder for Abhi',
      defaultPath,
      buttonLabel: 'Open folder',
      properties: ['openDirectory', 'createDirectory'],
    };
    const result = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options);
    if (result.canceled || !result.filePaths?.length) return null;
    return result.filePaths[0];
  });
}

async function startBackend() {
  serverHandle = await createAbhiServer();
  await new Promise((resolve, reject) => {
    serverHandle.server.once('error', reject);
    serverHandle.server.listen(0, '127.0.0.1', resolve);
  });
  const address = serverHandle.server.address();
  baseUrl = `http://127.0.0.1:${address.port}`;
}

function buildContextMenu(win, params) {
  const template = [];
  if (params.isEditable) {
    template.push(
      { role: 'cut', enabled: params.editFlags.canCut },
      { role: 'copy', enabled: params.editFlags.canCopy },
      { role: 'paste', enabled: params.editFlags.canPaste },
      { type: 'separator' },
      { role: 'selectAll' },
    );
  } else if (params.selectionText && params.selectionText.trim()) {
    template.push({ role: 'copy' });
  }
  if (DEV) {
    if (template.length) template.push({ type: 'separator' });
    template.push({
      label: 'Inspect',
      click: () => win.webContents.inspectElement(params.x, params.y),
    });
  }
  if (!template.length) return;
  Menu.buildFromTemplate(template).popup({ window: win });
}

function createWindow() {
  const dark = nativeTheme.shouldUseDarkColors;
  const win = new BrowserWindow({
    width: 1380,
    height: 880,
    minWidth: 940,
    minHeight: 620,
    show: false,
    title: 'Abhi',
    icon: fs.existsSync(ICON_PATH) ? ICON_PATH : undefined,
    backgroundColor: dark ? '#121210' : '#f3f2ee',
    frame: false,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
      webSecurity: true,
    },
  });
  mainWindow = win;

  const notifyMaximized = () => {
    if (!win.isDestroyed()) win.webContents.send('window:maximized-changed', win.isMaximized());
  };
  win.on('maximize', notifyMaximized);
  win.on('unmaximize', notifyMaximized);

  win.once('ready-to-show', () => {
    win.show();
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) shell.openExternal(url).catch(() => {});
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    if (!baseUrl || !url.startsWith(baseUrl)) event.preventDefault();
  });
  win.webContents.on('context-menu', (_event, params) => buildContextMenu(win, params));
  win.webContents.on('before-input-event', (event, input) => {
    if (input.type !== 'keyDown') return;
    if (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i')) {
      event.preventDefault();
      win.webContents.toggleDevTools();
    } else if (input.key === 'F5' || (input.control && input.key.toLowerCase() === 'r' && DEV)) {
      event.preventDefault();
      win.webContents.reload();
    }
  });

  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null;
  });

  win.loadURL(baseUrl);
  return win;
}

app.whenReady().then(async () => {
  Menu.setApplicationMenu(null);
  registerIpc();
  try {
    await startBackend();
  } catch (error) {
    dialog.showErrorBox('Abhi could not start', String(error?.message || error));
    app.quit();
    return;
  }
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0 && baseUrl) createWindow();
  });
}).catch((error) => {
  dialog.showErrorBox('Abhi could not start', String(error?.stack || error));
  app.quit();
});

app.on('window-all-closed', () => {
  app.quit();
});

app.on('before-quit', () => {
  try {
    serverHandle?.server?.close();
  } catch {
    // nothing to close
  }
});
