import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({
    plugins: [react()],
    server: {
        host: '0.0.0.0',
        port: 5173,
        proxy: {
            '/api': 'http://127.0.0.1:8002',
            '/ops': 'http://127.0.0.1:8002',
            '/audio': 'http://127.0.0.1:8001',
            '/outputs': 'http://127.0.0.1:8003',
            '/vision': 'http://127.0.0.1:8003',
            '/avatar': 'http://127.0.0.1:8003',
            '/ws/avatar': {
                target: 'ws://127.0.0.1:8003',
                ws: true,
            },
        },
    },
});
