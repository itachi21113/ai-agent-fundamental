"""Input schema for the current-datetime tool."""

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator


class DateTimeInput(BaseModel):
    """Validate arguments for retrieving the current time."""

    model_config = ConfigDict(extra="forbid", strict=True)

    timezone: StrictStr | None = Field(
        default="UTC",
        description="IANA timezone identifier; defaults to UTC.",
    )

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Timezone must not be empty.")
        return value
