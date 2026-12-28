import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  // The backend's CORS list allows this port, so fail rather than drift to another one.
  server: { host: '127.0.0.1', port: 5173, strictPort: true },
})
