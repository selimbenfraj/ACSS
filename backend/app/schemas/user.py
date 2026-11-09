from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=240, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=256)


class BootstrapRequest(BaseModel):
    email: str = Field(min_length=5, max_length=240, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=12, max_length=256)
    full_name: str = Field(min_length=2, max_length=160)


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class UserCreate(BaseModel):
    email: str = Field(min_length=5, max_length=240, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    full_name: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=12, max_length=256)
    role: str = Field(pattern=r"^(Admin|Support Manager|Support Agent|Customer)$")


class UserUpdate(BaseModel):
    role: str | None = Field(default=None, pattern=r"^(Admin|Support Manager|Support Agent|Customer)$")
    is_active: bool | None = None
