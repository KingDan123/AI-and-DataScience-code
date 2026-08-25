import csv
import os
import sys


def csv_to_sql(csv_file_path, table_name, output_sql_path=None):
  """Converts a CSV file into a PostgreSQL/SQL INSERT script."""
  if not os.path.exists(csv_file_path):
    print(f"Error: File '{csv_file_path}' not found.")
    return

  if output_sql_path is None:
    output_sql_path = os.path.splitext(csv_file_path)[0] + ".sql"

  try:
    with open(csv_file_path, mode="r", encoding="utf-8") as csv_file:
      reader = csv.reader(csv_file)
      headers = next(reader, None)

      if not headers:
        print("Error: CSV file is empty.")
        return

      # Sanitize column names for safe SQL usage
      clean_headers = [
          h.strip().lower().replace(" ", "_").replace("-", "_")
          for h in headers
      ]

      sql_statements = []
      sql_statements.append("-- Auto-generated SQL script from CSV")
      sql_statements.append(f"CREATE TABLE IF NOT EXISTS {table_name} (")

      # Define columns (defaulting to TEXT for flexibility; adjust types as needed)
      col_defs = [f"    {col} TEXT" for col in clean_headers]
      sql_statements.append(",\n".join(col_defs))
      sql_statements.append(");\n")

      # Process data rows
      for row in reader:
        if not row:
          continue  # Skip empty lines

        # Pad row if columns are missing or truncate if extra
        if len(row) < len(headers):
          row.extend([""] * (len(headers) - len(row)))
        elif len(row) > len(headers):
          row = row[: len(headers)]

        escaped_values = []
        for val in row:
          val_str = val.strip()
          if val_str.lower() in ("null", "none", ""):
            escaped_values.append("NULL")
          else:
            # Escape single quotes by doubling them up for SQL safety
            safe_val = val_str.replace("'", "''")
            escaped_values.append(f"'{safe_val}'")

        cols_joined = ", ".join(clean_headers)
        vals_joined = ", ".join(escaped_values)
        insert_stmt = f"INSERT INTO {table_name} ({cols_joined}) VALUES ({vals_joined});"
        sql_statements.append(insert_stmt)

      # Write output SQL file
      with open(output_sql_path, mode="w", encoding="utf-8") as sql_file:
        sql_file.write("\n".join(sql_statements))

      print(f"Successfully converted '{csv_file_path}' to '{output_sql_path}'")

  except Exception as e:
    print(f"An error occurred: {e}")


if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("Usage: python csv_to_sql.py <path_to_csv> [table_name]")
  else:
    csv_path = sys.argv[1]
    t_name = sys.argv[2] if len(sys.argv) > 2 else "imported_data"
    csv_to_sql(csv_path, t_name)