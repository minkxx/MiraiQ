# MiraiQ

Personal anime recommendation engine powered by your AniList taste. A three-part project:

| Part | Directory | Description |
|------|-----------|-------------|
| **Python package** | `package/` | Standalone `miraiq` CLI + library (sync, train, recommend, …) |
| **Backend** | `backend/` | Flask HTTP API wrapping `miraiq` for a React frontend |
| **Frontend** | `web/` | React TypeScript app (Vite) |

## Install

**Python package (CLI):**
```bash
python -m pip install -e ./package
miraiq recommend your_username
```

First use syncs the list, prepares the shared catalog and trains a personal model. See the [CLI guide](package/README.md) for storage, refresh options and offline tests.

**Backend:**
```bash
python -m pip install -e ./package -r backend/requirements.txt
python -m backend.run
```

**Frontend:**
```bash
cd web
bun install
bun run dev
```

Requires Python 3.10+ for the package/backend, Node.js for the frontend.

## License

MIT — see [LICENSE](LICENSE)
