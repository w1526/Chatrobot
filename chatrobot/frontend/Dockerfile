FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html
COPY memory.html /usr/share/nginx/html/memory.html
COPY audio-worklet/ /usr/share/nginx/html/audio-worklet/

EXPOSE 80
