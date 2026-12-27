import { isDevMode } from '@angular/core';

// In development, `ng serve` proxies /api to the local FastAPI (proxy.conf.json).
// In production (GitHub Pages) there is no proxy, so point at your deployed backend.
// Replace with your backend URL, e.g. https://new-rag-backend.onrender.com/api
// const PROD_API = 'https://YOUR-BACKEND-URL/api';

const PROD_API = 'https://new-rag-backend.onrender.com/api/';
export const API = isDevMode() ? '/api' : PROD_API;
