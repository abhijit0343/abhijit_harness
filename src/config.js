import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const APP_NAME = 'Yantra';
export const APP_VERSION = '1.0.0';

export function expandHome(input) {
  if (typeof input !== 'string') return input;
  const value = input.trim();
  if (value === '~') return os.homedir();
  if (value.startsWith('~/')) return path.join(os.homedir(), value.slice(2));
  return value;
}

export function resolveAppHome(env = process.env) {
  const share = path.join(os.homedir(), '.local', 'share');
  const legacy = path.join(share, 'abhi');
  const home = path.join(share, 'yantra');
  const configured = env.YANTRA_HOME || env.ABHI_HOME ||
    (fs.existsSync(path.join(legacy, 'config.json')) && !fs.existsSync(path.join(home, 'config.json')) ? legacy : home);
  return path.resolve(expandHome(configured));
}

export function createConfigStore(appHome) {
  const file = path.join(appHome, 'config.json');
  let data = { workspace: null, recent: [] };
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (parsed && typeof parsed === 'object') {
      data = {
        workspace: typeof parsed.workspace === 'string' ? parsed.workspace : null,
        recent: Array.isArray(parsed.recent) ? parsed.recent.filter((p) => typeof p === 'string') : [],
      };
    }
  } catch {
    // First run or unreadable config: start clean.
  }

  function persist() {
    fs.mkdirSync(appHome, { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2));
    fs.renameSync(tmp, file);
  }

  return {
    get workspace() {
      return data.workspace;
    },
    get recent() {
      return data.recent;
    },
    setWorkspace(workspace) {
      data.workspace = workspace;
      data.recent = [workspace, ...data.recent.filter((p) => p !== workspace)].slice(0, 6);
      persist();
    },
    clearWorkspace() {
      data.workspace = null;
      persist();
    },
  };
}

export function defaultWorkspaceCandidates() {
  const home = os.homedir();
  return [
    path.join(home, 'Projects', 'projects'),
    path.join(home, 'Projects'),
    path.join(home, 'Documents'),
    path.join(home, 'Desktop'),
  ];
}
