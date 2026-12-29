"""MiraiQ command registry and terminal error handling."""

from __future__ import annotations

import typer

from . import discovery, manage, training

app = typer.Typer(
    name="miraiq",
    help="Start with miraiq recommend NAME.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.command()(discovery.recommend)
app.command()(discovery.feedback)
app.command()(manage.sync)
app.command()(training.train)
app.command()(manage.info)
app.command(rich_help_panel="Explore")(discovery.explain)
app.command(rich_help_panel="Explore")(training.taste)
app.command(rich_help_panel="Explore")(discovery.tags)
app.command(rich_help_panel="Manage")(training.evaluate)
app.command(rich_help_panel="Manage")(manage.catalog)
app.command(rich_help_panel="Manage")(manage.embed)
app.command(rich_help_panel="Manage")(manage.clear)
app.command("fetch-catalog", hidden=True)(manage.catalog)


def main() -> None:
    try:
        app()
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise SystemExit(1) from exc
