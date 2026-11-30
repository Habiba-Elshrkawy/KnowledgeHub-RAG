
import pyodbc
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Check installed SQL Server ODBC drivers
drivers = pyodbc.drivers()
print("Available drivers:", drivers)

# Select an installed SQL Server driver
sql_drivers = [
    d for d in drivers
    if "SQL Server" in d
]

if not sql_drivers:
    raise RuntimeError("No SQL Server ODBC driver found.")

driver = sql_drivers[-1]

# Connection settings
connection_url = URL.create(
    "mssql+pyodbc",
    host=".",
    database="KnowledgeHubDB",
    query={
        "driver": driver,
        "trusted_connection": "yes",
        "TrustServerCertificate": "yes"
    }
)

# Create connection
engine = create_engine(connection_url)

# Test connection
with engine.connect() as connection:
    result = connection.execute(
        text("SELECT DB_NAME()")
    )
    print("Connected successfully!")
    print("Database:", result.scalar())
