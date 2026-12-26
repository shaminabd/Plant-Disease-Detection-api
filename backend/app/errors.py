import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

log = logging.getLogger("plant")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def reply(status: int, code: str, message: str) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"code": code, "message": message}, status, headers)


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    def api_error(_: Request, e: ApiError):
        return reply(e.status, e.code, e.message)

    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, e: RequestValidationError):
        first = e.errors()[0]
        field = str(first["loc"][-1]) if first["loc"] else "request"
        return reply(422, f"invalid_{field}", first["msg"])

    @app.exception_handler(OperationalError)
    def database_down(_: Request, e: OperationalError):
        log.error("database error: %s", e.orig)
        return reply(503, "database_unavailable", "the database is not available, try again later")
