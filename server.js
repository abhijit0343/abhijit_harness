import { createAbhiServer } from './src/app.js';

const host = '127.0.0.1';
const port = Number(process.env.ABHI_PORT || 4173);

try {
  const { server } = await createAbhiServer();
  server.on('error', (error) => {
    if (error.code === 'EADDRINUSE') {
      console.error(`[abhi] port ${port} is already in use`);
      process.exit(2);
    }
    console.error('[abhi] server error:', error);
    process.exit(1);
  });
  server.listen(port, host, () => {
    console.log(`[abhi] listening on http://${host}:${port}`);
  });
} catch (error) {
  console.error('[abhi] failed to start:', error);
  process.exit(1);
}
