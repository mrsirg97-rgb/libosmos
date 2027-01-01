# osmos in a container

For Strix Halo and Gorgon Halo (gfx1151): Fedora 44 with AMD's ROCm 10.1 and the NPU library, nothing to compile. The host needs Linux with the amdgpu driver, GPU memory raised as in the main [README](../README.md), and Docker or Podman with Compose. The CUDA build has no image yet.

```sh
cd docker
cp env.example .env     # set OSMOS_PACK and OSMOS_MODELS
docker compose up -d
docker compose logs -f  # the download, then "the engine is ready"
```

The API is at `http://127.0.0.1:8091/v1`. The first start downloads the pack; later ones start straight away.

- **Packs:** `docker compose run --rm osmos --list`. `OSMOS_OPTIONS` takes the installer's pack options (`--vision`, `--ctx 65536`, ...).
- **NPU:** uncomment the two NPU lines in `.env`. It can hang or reset the machine, and needs power firmware 10.100.8.0 or newer: [read this first](../README.md#npu).
- **Your network:** set `OSMOS_BIND=0.0.0.0` and `OSMOS_API_KEY`; it does not start without the key. Add the name clients use to `OSMOS_ALLOW_HOST`. osmos-api's "without --api-key" warning is about the container's own network; the port stays on `OSMOS_BIND`.
- **Other containers** in the same Compose project reach it at `http://osmos:8091/v1`.
- **Packs you already installed** in `OSMOS_MODELS` are served as they are. If their files link to another folder, add that folder to `volumes` at the same path.
- **Ownership:** under Docker the files it downloads belong to root; under rootless Podman, to you.
- **The machine's checks:** `docker compose run --rm osmos --doctor`. It cannot read the power profile from inside.
- **Build it yourself:** `docker compose build`.
