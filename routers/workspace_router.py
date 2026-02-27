from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from database import get_db
from models import Workspace
from schemas import WorkspaceCreate, WorkspaceResponse

router = APIRouter(prefix="/workspaces", tags=["Workspaces"])


# ---------------- CREATE WORKSPACE ----------------
@router.post("/", response_model=WorkspaceResponse)
def create_workspace(
    request: WorkspaceCreate,
    db: Session = Depends(get_db),
):

    new_workspace = Workspace(
        name=request.name,
        owner_id=1  # default user
    )

    db.add(new_workspace)
    db.commit()
    db.refresh(new_workspace)

    return new_workspace


# ---------------- LIST USER WORKSPACES ----------------
@router.get("/", response_model=List[WorkspaceResponse])
def list_workspaces(
    db: Session = Depends(get_db),
):

    workspaces = db.query(Workspace).all()

    return workspaces


# ---------------- DELETE WORKSPACE ----------------
@router.delete("/{workspace_id}")
def delete_workspace(
    workspace_id: int,
    db: Session = Depends(get_db),
):

    workspace = db.query(Workspace).filter(
        Workspace.id == workspace_id,
    ).first()

    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    db.delete(workspace)
    db.commit()

    return {"message": "Workspace deleted successfully"}