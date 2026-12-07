"""Input schema for the temperature-conversion tool."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    model_validator,
)


TemperatureNumber = Annotated[
    StrictInt | StrictFloat,
    Field(allow_inf_nan=False),
]


class TemperatureInput(BaseModel):
    """Validate arguments for converting a temperature."""

    model_config = ConfigDict(extra="forbid", strict=True)

    value: TemperatureNumber = Field(description="Finite temperature value to convert.")
    from_unit: Literal["C", "F", "K"] = Field(
        description="Source temperature unit: Celsius (C), Fahrenheit (F), or Kelvin (K)."
    )
    to_unit: Literal["C", "F", "K"] = Field(
        description="Destination temperature unit: Celsius (C), Fahrenheit (F), or Kelvin (K)."
    )

    @model_validator(mode="after")
    def validate_absolute_zero(self) -> "TemperatureInput":
        absolute_zero = {"C": -273.15, "F": -459.67, "K": 0.0}
        if self.value < absolute_zero[self.from_unit]:
            raise ValueError(f"Temperature is below absolute zero for {self.from_unit}.")
        return self
