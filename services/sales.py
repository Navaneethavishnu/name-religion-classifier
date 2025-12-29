import pandas as pd

def get_sales_summary():
    # Load your data
    sales = pd.read_csv("sample_data/Online_Sales.csv")
    customer = pd.read_excel("sample_data/CustomersData.xlsx")

    # Convert to datetime
    sales['Transaction_Date'] = pd.to_datetime(sales['Transaction_Date'])
    sales['sale_month'] = sales['Transaction_Date'].dt.month

    # Find acquisition date per customer
    minData = sales.groupby('CustomerID').agg({'Transaction_Date':'min'}).reset_index()
    minData = minData.rename(columns={'CustomerID': 'Customer_Count'})
    minData['sale_month'] = minData['Transaction_Date'].dt.month

    # Count customers acquired per month
    monthCount = minData.groupby('sale_month').agg({'Customer_Count':'count'}).reset_index()

    # Prepare results
    min_row = monthCount.loc[[monthCount['Customer_Count'].idxmin()]].to_dict(orient="records")
    max_row = monthCount.loc[[monthCount['Customer_Count'].idxmax()]].to_dict(orient="records")

    return {
        "month_wise_counts": monthCount.to_dict(orient="records"),
        "min_month": min_row,
        "max_month": max_row
    }
