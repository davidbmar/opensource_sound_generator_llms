import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        // SSE support: disable proxy buffering for event streams so
        // progress events flow through in real-time
        configure: (proxy) => {
          proxy.on('proxyRes', (proxyRes, req, res) => {
            if (proxyRes.headers['content-type']?.includes('text/event-stream')) {
              // Flush headers immediately so the browser starts reading
              res.flushHeaders()
              // Pipe each chunk directly to the client without buffering
              proxyRes.on('data', (chunk: Buffer) => {
                res.write(chunk)
              })
              proxyRes.on('end', () => {
                res.end()
              })
            }
          })
        },
      },
    },
  },
})
