# CreatorPilot frontend (M4) — Next.js production image.
#
# The NEXT_PUBLIC_* values are inlined at build time, so the API origin the
# browser will use has to be supplied as a build argument:
#     docker build -f frontend/Dockerfile \
#         --build-arg NEXT_PUBLIC_API_URL=https://api.example.com frontend
FROM node:22-alpine

WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ARG NEXT_PUBLIC_USE_MOCKS=false
ARG NEXT_PUBLIC_AUTH_ENABLED=false
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_PUBLIC_USE_MOCKS=$NEXT_PUBLIC_USE_MOCKS \
    NEXT_PUBLIC_AUTH_ENABLED=$NEXT_PUBLIC_AUTH_ENABLED

# API_INTERNAL_URL is read at run time, not inlined: set it on the container
# (compose does, as http://api:8000) when the server reaches the API elsewhere.
RUN npm run build

EXPOSE 3000
CMD ["npm", "start"]
