"""Input schema for the weather tool."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, model_validator


Coordinate = Annotated[
    StrictInt | StrictFloat,
    Field(allow_inf_nan=False),
]


class WeatherInput(BaseModel):
    """Validate location and units for a weather lookup."""

    model_config = ConfigDict(extra="forbid", strict=True)

    city: StrictStr | None = Field(
        default=None,
        description="City name; mutually exclusive with latitude and longitude.",
    )
    latitude: Coordinate | None = Field(
        default=None,
        description="Latitude from -90 to 90; provide together with longitude.",
    )
    longitude: Coordinate | None = Field(
        default=None,
        description="Longitude from -180 to 180; provide together with latitude.",
    )
    units: Literal["metric", "imperial"] = Field(
        default="metric",
        description="Temperature and wind measurement system.",
    )

    @model_validator(mode="after")
    def validate_location(self) -> "WeatherInput":
        city = self.city
        latitude = self.latitude
        longitude = self.longitude
        has_city = city is not None
        has_latitude = latitude is not None
        has_longitude = longitude is not None

        if has_city and (has_latitude or has_longitude):
            raise ValueError("Provide either city or coordinates, not both.")
        if city is not None:
            if not city.strip():
                raise ValueError("City must not be empty.")
            return self
        if not has_latitude and not has_longitude:
            raise ValueError("Provide a city or both latitude and longitude.")
        if not has_latitude or not has_longitude:
            raise ValueError("Latitude and longitude must be provided together.")
        if latitude is None or not -90 <= latitude <= 90:
            raise ValueError("Latitude must be between -90 and 90.")
        if longitude is None or not -180 <= longitude <= 180:
            raise ValueError("Longitude must be between -180 and 180.")
        return self
