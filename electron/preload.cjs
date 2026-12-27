const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('yantraDesktop', {
  isDesktop: true,
  pickFolder: (startPath) =>
    ipcRenderer.invoke('dialog:pick-folder', typeof startPath === 'string' ? startPath : ''),
  minimize: () => ipcRenderer.send('window:minimize'),
  toggleMaximize: () => ipcRenderer.send('window:toggle-maximize'),
  close: () => ipcRenderer.send('window:close'),
  isMaximized: () => Boolean(ipcRenderer.sendSync('window:is-maximized-sync')),
  onMaximizedChange: (callback) => {
    const handler = (_event, maximized) => {
      if (typeof callback === 'function') callback(Boolean(maximized));
    };
    ipcRenderer.on('window:maximized-changed', handler);
    return () => ipcRenderer.removeListener('window:maximized-changed', handler);
  },
});
