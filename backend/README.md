# MiraiQ local API

Run from the repository root in an active virtual environment.

```sh
python -m pip install -e ./package -r backend/requirements.txt
python -m backend.run
```

The API shares the CLI's data directory. Set `MIRAIQ_CACHE_DIR` on the server to override it.
Install `-e './package[semantic]'` to build synopsis embeddings.

```sh
curl --json '{"limit":10}' http://127.0.0.1:5000/api/v1/users/minkxx/recommend
```

Use the prefix `/api/v1`. Send POST options as JSON and GET options as query parameters.
Use snake_case option names and JSON arrays for repeated filters. Training and recommendations
default to `auto`. Pass `model` or `model_name` to override it.

| CLI command | Method and path | Example options |
| --- | --- | --- |
| recommend | POST /users/{name}/recommend | `{"mode":"surprise","seed":42}` |
| saved feedback | GET /users/{name}/feedback | Preferred and hidden anime |
| feedback | POST /users/{name}/feedback | `{"anime_id":1,"action":"more"}` |
| explain | GET /users/{name}/explain/{anime_id} | `?model=auto` |
| taste | GET /users/{name}/taste | `?top=10` |
| tags | GET /tags | `?genres=true&search=drama` |
| sync | POST /users/{name}/sync | `{}` |
| info | GET /users/{name}/info | |
| train | POST /users/{name}/train | `{"personalized":true}` |
| evaluate | POST /users/{name}/evaluate | `{"auto":true,"save":"first"}` |
| catalog | POST /catalog | `{"limit":2000}` |
| embed | POST /embed | `{"encoder":"minilm"}` |
| clear | POST /users/{name}/clear | `{"yes":true}` removes only this user's local data |

List sync includes AniList avatar and banner URLs. Send `{"profile_only":true}` to the sync route
or run `miraiq sync NAME --profile-only` to refresh just these images for an existing profile.
`GET /api/v1/profiles?user=Alice&user=Bob` reads up to six cached profiles without calling AniList.
`miraiq info NAME` displays the stored URLs when present.

The API has no authentication. Keep it local. Browser requests from localhost and
127.0.0.1 are allowed by default. Set `MIRAIQ_ORIGIN` for a specific frontend origin.

Run offline tests with `python -m unittest backend.test_api`.
