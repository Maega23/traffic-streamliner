"""Flask backend API and web analytics dashboard."""

from traffic_streamliner.web.routes import api_v1, register_error_handlers
from traffic_streamliner.web.session_manager import (
    RunLifecycleStatus,
    SimulationSessionManager,
)
from traffic_streamliner.web.validation import (
    ApiConflictError,
    ApiNotFoundError,
    ApiPayloadTooLargeError,
    ApiValidationError,
    BackendLimits,
)

__all__ = [
    "ApiConflictError",
    "ApiNotFoundError",
    "ApiPayloadTooLargeError",
    "ApiValidationError",
    "BackendLimits",
    "RunLifecycleStatus",
    "SimulationSessionManager",
    "api_v1",
    "register_error_handlers",
]
