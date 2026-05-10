# Railway Service Configs

This folder contains per-service Railway config-as-code files for the hosted deployment.

- API service config: `/deploy/railway/api.toml`
- Worker service config: `/deploy/railway/worker.toml`

Railway applies one config file per service. In each Railway service:

1. Open the service settings.
2. Set the config-as-code path to the matching file above.
3. Keep the repo root as the source directory for both services.

The PostgreSQL and Redis services should be provisioned from Railway templates, not from this repository.
