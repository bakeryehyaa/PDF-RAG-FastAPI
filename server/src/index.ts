import { createApp } from './app.js';
import { env } from './config/env.js';

const app = createApp();

app.listen(env.PORT, () => {
  console.log(
    `DocuChat RAG server running on http://localhost:${env.PORT} (${env.NODE_ENV})`,
  );
});
