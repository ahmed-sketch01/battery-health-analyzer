"""User-facing data errors (friendly messages, no tracebacks in the UI)."""


class DataValidationError(ValueError):
    """Raised when an imported file or input fails validation.

    ``user_message`` is safe and friendly to show in the UI; ``hint`` suggests a fix.
    """

    def __init__(self, user_message: str, hint: str = "") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.hint = hint
