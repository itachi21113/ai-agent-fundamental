from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt


Number = Annotated[
    StrictInt | StrictFloat,
    Field(
        allow_inf_nan=False,
        description="A finite numeric operand.",
    ),
]


class CalculatorInput(BaseModel):
    """Validate input arguments for the calculator tool."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    a: Number = Field(
        description="First numeric operand."
    )

    b: Number = Field(
        description="Second numeric operand."
    )

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
    ] = Field(
        description="Arithmetic operation to perform."
    )