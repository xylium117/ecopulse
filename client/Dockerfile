FROM nginx:1.31-alpine

COPY client/nginx.conf /etc/nginx/conf.d/default.conf
COPY client/ /usr/share/nginx/html/

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
