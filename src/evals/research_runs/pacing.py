"""Space synchronous provider attempts, including retries, across all cases."""

from dataclasses import dataclass, field
from time import monotonic, sleep

from httpx import Request, Response


@dataclass
class RequestPacer:
    interval_seconds: float = 6.2
    request_times: list[float] = field(default_factory=list)
    response_statuses: list[int] = field(default_factory=list)

    def before_request(self, _request: Request) -> None:
        if self.request_times:
            wait = self.request_times[-1] + self.interval_seconds - monotonic()
            if wait > 0:
                sleep(wait)
        self.request_times.append(monotonic())

    def after_response(self, response: Response) -> None:
        self.response_statuses.append(response.status_code)
