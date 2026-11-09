import hmac
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.config import settings
from app.core.security import create_access_token, get_current_user, hash_password, verify_password
from app.database.session import get_db
from app.models.user import User
from app.schemas.user import BootstrapRequest, LoginRequest, TokenOut, UserOut, UserCreate, UserUpdate
from app.core.security import require_roles

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


@router.get("/config")
def auth_config():
    return {"auth_required": settings.auth_required, "bootstrap_enabled": bool(settings.bootstrap_admin_email and settings.bootstrap_admin_password)}


@router.post("/bootstrap", response_model=UserOut)
def bootstrap_admin(payload: BootstrapRequest, db: Session = Depends(get_db)):
    if not settings.bootstrap_admin_email or not settings.bootstrap_admin_password:
        raise HTTPException(403, "Bootstrap is disabled; configure bootstrap credentials in the server environment")
    if not hmac.compare_digest(payload.email.lower(), settings.bootstrap_admin_email.lower()) or not hmac.compare_digest(payload.password, settings.bootstrap_admin_password):
        raise HTTPException(403, "Bootstrap credentials do not match server configuration")
    if (db.scalar(select(func.count(User.id))) or 0) > 0:
        raise HTTPException(409, "An account already exists; bootstrap is one-time only")
    user = User(email=payload.email.lower(), full_name=payload.full_name, password_hash=hash_password(payload.password), role="Admin", is_active=True)
    db.add(user); db.commit(); db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    try:
        token = create_access_token(user)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    return {"access_token": token, "expires_in": settings.access_token_expire_seconds, "user": user}


@router.get("/me", response_model=UserOut)
def me(user: User | None = Depends(get_current_user)):
    if user is None:
        raise HTTPException(401, "Authentication is disabled in local development mode")
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), admin: User = Depends(require_roles("Admin", allow_unauthenticated=False))):
    return db.scalars(select(User).order_by(User.created_at.asc())).all()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(payload: UserCreate, db: Session = Depends(get_db), admin: User = Depends(require_roles("Admin", allow_unauthenticated=False))):
    email = payload.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=email, full_name=payload.full_name, password_hash=hash_password(payload.password), role=payload.role, is_active=True)
    db.add(user); db.commit(); db.refresh(user)
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, payload: UserUpdate, db: Session = Depends(get_db), admin: User = Depends(require_roles("Admin", allow_unauthenticated=False))):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    changes = payload.model_dump(exclude_unset=True)
    if user.id == admin.id and changes.get("is_active") is False:
        raise HTTPException(422, "You cannot deactivate your own account")
    if user.id == admin.id and changes.get("role") not in (None, "Admin"):
        raise HTTPException(422, "You cannot remove your own administrator role")
    if user.role == "Admin" and (changes.get("is_active") is False or changes.get("role") not in (None, "Admin")):
        active_admins = db.scalar(select(func.count(User.id)).where(User.role == "Admin", User.is_active.is_(True))) or 0
        if active_admins <= 1:
            raise HTTPException(422, "The workspace must retain at least one active administrator")
    for key, value in changes.items():
        if value is not None:
            setattr(user, key, value)
    db.commit(); db.refresh(user)
    return user
