"""Input schema for the web-search tool."""

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator


class WebSearchInput(BaseModel):
    """Validate arguments for a web search."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: StrictStr = Field(description="Non-empty search query.")
    max_results: StrictInt = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of results to return, from 1 to 10.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Search query must not be empty.")
        return value
