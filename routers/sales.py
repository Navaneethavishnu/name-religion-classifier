from fastapi import APIRouter

from services.sales import get_sales_summary

router = APIRouter(
    prefix="/sales",
    tags=["Sales"]
)

@router.get("/summary")
def sales_summary():
    return get_sales_summary()
