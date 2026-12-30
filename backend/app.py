import os

import httpx
from flask import Flask
from flask_cors import CORS
from miraiq.anilist.client import AniListError
from miraiq.data import DataStore
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from .api import discovery, manage, training


def create_app(store: DataStore | None = None) -> Flask:
    app = Flask(__name__)
    app.extensions["miraiq"] = store or DataStore()
    CORS(app, origins=os.getenv("MIRAIQ_ORIGIN", r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"))
    for module in (manage, training, discovery):
        app.register_blueprint(module.api, url_prefix="/api/v1")

    @app.errorhandler(ValidationError)
    def invalid_input(error):
        issue = error.errors()[0]
        field = ".".join(map(str, issue["loc"])) or "request"
        return {"error": f"{field}: {issue['msg']}"}, 400

    @app.errorhandler(ValueError)
    def invalid_operation(error):
        return {"error": str(error)}, 400

    @app.errorhandler(AniListError)
    @app.errorhandler(httpx.HTTPError)
    def upstream_error(error):
        return {"error": "Upstream request failed"}, 502

    @app.errorhandler(HTTPException)
    def http_error(error):
        response = error.get_response()
        response.set_data(app.json.dumps({"error": error.name}))
        response.mimetype = "application/json"
        return response

    return app


app = create_app()


def main():
    app.run(
        host=os.getenv("MIRAIQ_HOST", "127.0.0.1"),
        port=int(os.getenv("MIRAIQ_PORT", "5000")),
        debug=os.getenv("MIRAIQ_DEBUG", "").lower() in ("1", "true", "yes"),
    )


if __name__ == "__main__":
    main()
