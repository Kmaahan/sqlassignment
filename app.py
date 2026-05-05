import os
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from groq import Groq

# ==============================
# 🔐 LOAD ENV VARIABLES
# ==============================
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("❌ GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

# ==============================
# 📂 LOAD CSV + CLEAN
# ==============================
df = pd.read_csv("Titanic-Dataset.csv")

# ✅ Remove duplicate columns
df = df.loc[:, ~df.columns.duplicated()]

# Optional: strip spaces from column names
df.columns = df.columns.str.strip()

print("✅ Columns:", df.columns.tolist())

# ==============================
# 🛢️ SQLITE DATABASE
# ==============================
conn = sqlite3.connect("Titanic-Dataset.db")

# ✅ Use lowercase table name consistently
TABLE_NAME = "titanic"

df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)

# ==============================
# 🧠 CLEAN SQL FUNCTION
# ==============================
def clean_sql(sql):
    return sql.replace("```sql", "").replace("```", "").strip()

# ==============================
# 🤖 GENERATE SQL USING GROQ
# ==============================
def generate_sql(question):
    prompt = f"""
You are an expert SQL analyst.

Table name: {TABLE_NAME}

Columns:
{', '.join(df.columns)}

Convert the following question into a valid SQLite SQL query.

Rules:
- Only return SQL query
- No explanation
- Use correct column names exactly
- Use LIMIT 10 when needed
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": "You generate only SQL queries."},
            {"role": "user", "content": prompt + f"\nQuestion:\n{question}"}
        ]
    )

    return clean_sql(response.choices[0].message.content)

# ==============================
# 📊 PLOT FUNCTION (FIXED)
# ==============================
def plot_data(result_df):
    try:
        if result_df.empty:
            print("⚠️ Empty result, nothing to plot.")
            return

        if result_df.shape[1] < 2:
            print("⚠️ Need at least 2 columns to plot.")
            return

        x = result_df.iloc[:, 0]
        y = result_df.iloc[:, 1]

        # ✅ Convert safely
        x = x.astype(str)

        # Convert y to numeric (fixes your error)
        y = pd.to_numeric(y, errors='coerce')

        # Drop NaN values
        valid = ~y.isna()
        x = x[valid]
        y = y[valid]

        if len(x) == 0:
            print("⚠️ No valid numeric data to plot.")
            return

        plt.figure()
        plt.bar(x, y)
        plt.xlabel(result_df.columns[0])
        plt.ylabel(result_df.columns[1])
        plt.title("Query Visualization")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print("❌ Plot Error:", e)

# ==============================
# 🚀 MAIN LOOP
# ==============================
print("\n🚀 AI SQL Data Analyst (SQLite + Groq)")
print("Type 'exit' to quit\n")

while True:
    question = input("💬 Ask your question: ")

    if question.lower() == "exit":
        print("👋 Exiting...")
        break

    try:
        # 🧠 Generate SQL
        sql_query = generate_sql(question)

        print("\n🧾 Generated SQL:")
        print(sql_query)

        # 🔍 Execute SQL
        result_df = pd.read_sql_query(sql_query, conn)

        print("\n📊 Result:")
        print(result_df.head())

        # 📈 Plot
        plot_data(result_df)

    except Exception as e:
        print("❌ Error:", e)