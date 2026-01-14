import pandas as pd
import matplotlib.pyplot as plt
import os

# ----------------------------------
# Step 1: Load Data
# ----------------------------------
try:
    sales_df = pd.read_csv("sales_data.csv")
    print("Sales data loaded successfully")
except FileNotFoundError:
    print("Error: sales_data.csv not found")
    exit()

# ----------------------------------
# Step 2: Data Exploration
# ----------------------------------
print("\nDataset Preview:")
print(sales_df.head())

print("\nDataset Info:")
print(sales_df.info())

print("\nMissing Values:")
print(sales_df.isnull().sum())

# ----------------------------------
# Step 3: Data Cleaning & Preparation
# ----------------------------------
# Convert Date column to datetime
sales_df["Date"] = pd.to_datetime(sales_df["Date"])

# Extract date parts
sales_df["Year"] = sales_df["Date"].dt.year
sales_df["Month"] = sales_df["Date"].dt.month
sales_df["Day"] = sales_df["Date"].dt.day

# ----------------------------------
# Step 4: Advanced Aggregations
# ----------------------------------

# 1️⃣ Monthly sales aggregation
monthly_sales = sales_df.groupby("Month")["Total_Sales"].sum()

# 2️⃣ Product-wise total sales
product_sales = sales_df.groupby("Product")["Total_Sales"].sum()

# 3️⃣ Region-wise sales
region_sales = sales_df.groupby("Region")["Total_Sales"].sum()

# ----------------------------------
# Step 5: Customer-Level Analysis
# ----------------------------------

# Create customer summary table
customer_summary = (
    sales_df
    .groupby("Customer_ID")
    .agg(
        total_spent=("Total_Sales", "sum"),
        total_quantity=("Quantity", "sum"),
        region=("Region", "first")
    )
    .reset_index()
)

# Identify top customers
top_customers = customer_summary.sort_values(
    by="total_spent",
    ascending=False
).head(5)

print("\nTop Customers:")
print(top_customers)

# ----------------------------------
# Step 6: Data Merging / Joining
# ----------------------------------
# Merge customer summary back to sales data
merged_df = pd.merge(
    sales_df,
    customer_summary,
    on="Customer_ID",
    how="left"
)

# ----------------------------------
# Step 7: Pivot Table (Mandatory)
# ----------------------------------
pivot_table = pd.pivot_table(
    merged_df,
    values="Total_Sales",
    index="Region",
    columns="Product",
    aggfunc="sum"
)

print("\nPivot Table (Region vs Product):")
print(pivot_table)

# ----------------------------------
# Step 8: Filtering with Multiple Conditions
# ----------------------------------
filtered_data = sales_df[
    (sales_df["Total_Sales"] > 50000) &
    (sales_df["Region"] == "East")
]

print("\nFiltered Data (High Sales + East Region):")
print(filtered_data)

# ----------------------------------
# Step 9: Visualizations
# ----------------------------------
os.makedirs("visualizations", exist_ok=True)

# Bar Chart – Product Sales
plt.figure(figsize=(8, 5))
product_sales.plot(kind="bar")
plt.title("Total Sales by Product")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("visualizations/product_sales_bar_chart.png")
plt.close()

# Line Chart – Monthly Sales Trend
plt.figure(figsize=(10, 5))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/monthly_sales_trend.png")
plt.close()

# Heatmap-style Pivot Visualization
plt.figure(figsize=(8, 5))
plt.imshow(pivot_table.fillna(0), aspect="auto")
plt.colorbar(label="Total Sales")
plt.xticks(range(len(pivot_table.columns)), pivot_table.columns)
plt.yticks(range(len(pivot_table.index)), pivot_table.index)
plt.title("Sales by Region and Product")
plt.tight_layout()
plt.savefig("visualizations/region_product_heatmap.png")
plt.close()

# ----------------------------------
# Step 10: Completion Message
# ----------------------------------
print("\nCustomer Sales Analysis Completed Successfully")
print("Visualizations saved in 'visualizations' folder")
