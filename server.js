import { createYantraServer } from './src/app.js';

const host = '127.0.0.1';
const port = Number((process.env.YANTRA_PORT || process.env.ABHI_PORT) || 4173);

try {
  const { server } = await createYantraServer();
  server.on('error', (error) => {
    if (error.code === 'EADDRINUSE') {
      console.error(`[yantra] port ${port} is already in use`);
      process.exit(2);
    }
    console.error('[yantra] server error:', error);
    process.exit(1);
  });
  server.listen(port, host, () => {
    console.log(`[yantra] listening on http://${host}:${port}`);
  });
} catch (error) {
  console.error('[yantra] failed to start:', error);
  process.exit(1);
}
