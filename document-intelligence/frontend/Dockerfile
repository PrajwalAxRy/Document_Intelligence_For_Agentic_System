# RHP Document Intelligence — frontend image (Milestone 5.4).
#
# Multi-stage: a Node 22 stage type-checks and builds the Vite app to static
# assets, then an nginx stage serves the immutable `dist/` bundle. Vite inlines
# `import.meta.env.*` at BUILD time, so the backend base URL must be supplied as
# a build argument (VITE_API_BASE) — it cannot be changed after the image is
# built. To point the UI at a different backend, rebuild with a new value:
#
#   docker build --build-arg VITE_API_BASE=https://api.example.com -t rhp-frontend .
#
# Under docker-compose the browser (host machine) reaches the backend, so the
# default resolves to the host-published port (http://localhost:8000), NOT the
# compose service name — see infra/docker-compose.yml for the wiring rationale.

# ── Build stage ────────────────────────────────────────────────────────────────
FROM node:22-slim AS build

WORKDIR /app

# Install with the lockfile for reproducible builds; dependency layer is cached
# until package manifests change.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Bake the backend base URL into the bundle. Defaulted to the compose-published
# host port; override via --build-arg for other environments.
ARG VITE_API_BASE=http://localhost:8000
ENV VITE_API_BASE=${VITE_API_BASE}

RUN npm run build

# ── Serve stage ─────────────────────────────────────────────────────────────────
FROM nginx:1.27-alpine AS serve

# SPA routing + a container healthcheck target.
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD wget -q -O /dev/null http://localhost:80/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
