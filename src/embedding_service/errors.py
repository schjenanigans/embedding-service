"""Error responses as RFC 9457 problem details."""

from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from embedding_service.schemas import FieldError, Problem, ValidationProblem


def add_error_handlers(app: FastAPI) -> None:
    """Return every error as problem details, without echoing the request."""
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(Exception, _internal_error)


def problem_response(problem: Problem, headers: dict[str, str] | None = None) -> JSONResponse:
    """Serialise a problem with the `application/problem+json` media type."""
    return JSONResponse(
        problem.model_dump(),
        status_code=problem.status,
        headers=headers,
        media_type="application/problem+json",
    )


def _problem(status: int, detail: str) -> Problem:
    """Build a problem titled with the status phrase, e.g. "Not Found" for 404."""
    return Problem(title=HTTPStatus(status).phrase, status=status, detail=detail)


def _pointer(location: tuple) -> str:
    """JSON Pointer into the request body: ("body", "texts", 1) becomes "#/texts/1"."""
    parts = location[1:] if location[:1] == ("body",) else location
    return "#" + "".join(f"/{part}" for part in parts)


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a 422 that lists every error in the request."""
    errors = [
        FieldError(pointer=_pointer(tuple(error["loc"])), type=error["type"], detail=error["msg"])
        for error in exc.errors()
    ]
    problem = ValidationProblem(
        title=HTTPStatus(422).phrase,
        status=422,
        detail="The request is invalid. `errors` lists what to change.",
        errors=errors,
    )
    return problem_response(problem)


async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    """Return 404, 405 and other HTTP errors as problem details."""
    return problem_response(_problem(exc.status_code, str(exc.detail)), headers=exc.headers)


async def _internal_error(request: Request, exc: Exception) -> JSONResponse:
    """Return a 500 that says nothing about the exception."""
    return problem_response(_problem(500, "The service failed to handle the request."))
