import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("OnlineRetail.csv", encoding="ISO-8859-1")

# =========================
# TASK 1: DATA UNDERSTANDING
# =========================
print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== SHAPE =====")
print(df.shape)

print("\n===== INFO =====")
print(df.info())

print("\n===== COLUMN NAMES =====")
print(df.columns)

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== NUMERICAL COLUMNS =====")
print(df.select_dtypes(include=np.number).columns)

print("\n===== CATEGORICAL COLUMNS =====")
print(df.select_dtypes(include='object').columns)

print("\n===== UNIQUE VALUES =====")
print(df.nunique().sort_values(ascending=False))


# =========================
# TASK 2: DATA CLEANING
# =========================
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATES =====")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Remove missing CustomerID
df = df.dropna(subset=['CustomerID'])

# Fix data types
df['CustomerID'] = df['CustomerID'].astype(int)

# Remove invalid values
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]

print("\n===== CLEANED DATA SHAPE =====")
print(df.shape)


# =========================
# TASK 3: EDA
# =========================

# Create Total Sales column
df['TotalSales'] = df['Quantity'] * df['UnitPrice']

# Convert date
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Top products
top_products = df['Description'].value_counts().head(10)
print("\n===== TOP PRODUCTS =====")
print(top_products)

# Top countries
country_sales = df.groupby('Country')['TotalSales'].sum().sort_values(ascending=False).head(10)
print("\n===== TOP COUNTRIES =====")
print(country_sales)

# Monthly sales
df['Month'] = df['InvoiceDate'].dt.to_period('M')
monthly_sales = df.groupby('Month')['TotalSales'].sum()
print("\n===== MONTHLY SALES =====")
print(monthly_sales)

# Top customers
top_customers = df.groupby('CustomerID')['TotalSales'].sum().sort_values(ascending=False).head(10)
print("\n===== TOP CUSTOMERS =====")
print(top_customers)


# =========================
# TASK 4: VISUALIZATIONS
# =========================

# 1. Top Products
top_products.plot(kind='bar')
plt.title("Top 10 Products")
plt.xlabel("Product")
plt.ylabel("Count")
plt.show()

# 2. Top Countries
country_sales.plot(kind='bar')
plt.title("Top Countries by Sales")
plt.xlabel("Country")
plt.ylabel("Sales")
plt.show()

# 3. Monthly Sales Trend
monthly_sales.plot(kind='line')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()

# 4. Quantity Distribution
df['Quantity'].hist(bins=50)
plt.title("Quantity Distribution")
plt.xlabel("Quantity")
plt.ylabel("Frequency")
plt.show()

# 5. Unit Price Outliers
df.boxplot(column='UnitPrice')
plt.title("Unit Price Outliers")
plt.show()